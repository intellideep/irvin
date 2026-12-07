# Stats

The Stats API tracks every LLM invocation, compression operation, and task resolution across the engine lifetime. Data persists in SQLite and survives engine restarts.

You use it to monitor API costs, measure compression savings, and audit autonomous agent behavior.

## Quickstart

Open a session, pull the global usage summary, and check a specific counter.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # 1. Get the full usage snapshot
        summary = await session.stats.get_summary()
        print(f"Total cost: ${summary['total_cost_usd']:.4f}")

        # 2. Check a specific aggregate counter
        saved = await session.stats.get_aggregate("tokens_saved")
        print(f"Tokens saved by compression: {saved:,}")

asyncio.run(main())
```

## Aggregated Snapshots

`get_summary()` returns a complete picture of engine usage. Use this for dashboards, billing alerts, and end-of-session reports.

```python
async with irvin_session() as session:
    summary = await session.stats.get_summary()
    print(f"LLM Calls: {summary['total_llm_calls']}")
    print(f"Success Rate: {summary['successful_llm_calls'] / max(1, summary['total_llm_calls']):.1%}")
```

### Result fields

The returned dictionary contains the following aggregate metrics:

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `total_llm_calls` | `int` | Total LLM requests made. |
| `successful_llm_calls` | `int` | Requests that returned a valid response. |
| `total_input_tokens` | `int` | Cumulative prompt tokens. |
| `total_output_tokens` | `int` | Cumulative completion tokens. |
| `total_tokens_saved` | `int` | Tokens eliminated by the compression pipeline. |
| `avg_compression_ratio` | `float` | Average ratio of compressed to original tokens. |
| `total_tasks` | `int` | Total agent tasks executed. |
| `successful_tasks` | `int` | Tasks that reached the convergence threshold. |
| `total_cost_usd` | `float` | Cumulative spend across all providers. |
| `avg_latency_ms` | `float` | Average LLM response time in milliseconds. |
| `total_cache_hit_tokens` | `int` | Prompt tokens served from provider cache. |
| `total_web_searches` | `int` | Total web search tool invocations. |
| `total_web_search_cost` | `float` | Cumulative cost of web search operations. |

## Specific Counters

Query individual aggregate counters without pulling the entire summary dictionary. Unknown or uninitialized keys return `0` instead of raising an error.

```python
async with irvin_session() as session:
    active = await session.stats.get_aggregate("active_sessions")
    fallbacks = await session.stats.get_aggregate("fallbacks_triggered")
    
    print(f"Active sessions: {active}")
    print(f"Compression fallbacks: {fallbacks}")
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `key` | `str` | Yes | — | The counter name. Must be a non-empty string. |

### Valid aggregate keys

| Key | Purpose |
| :--- | :--- |
| `tokens_saved` | Cumulative tokens eliminated by compression. |
| `skills_learned` | Total skill macros synthesized from successful interactions. |
| `tasks_resolved` | Total agent tasks that converged successfully. |
| `active_sessions` | Number of currently running engine sessions. |
| `fallbacks_triggered` | Times compression integrity was too low, triggering raw context fallback. |
| `premium_requests_used` | Pro/Enterprise API calls consumed against your quota. |

## LLM Call History

Inspect the exact payload, cost, and latency of every individual LLM request. Results are ordered by timestamp descending (newest first).

```python
async with irvin_session() as session:
    calls = await session.stats.get_llm_calls(limit=10, offset=0)

    for call in calls:
        print(f"{call['provider']} | {call['model']} | ${call['cost_usd']:.6f}")
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `limit` | `int` or `None` | No | `50` | Maximum number of records to return. Must be at least `1`. |
| `offset` | `int` or `None` | No | `0` | Number of records to skip for pagination. Cannot be negative. |

### Result fields

Every dictionary in the returned list contains:

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `id` | `int` | Unique database row identifier. |
| `timestamp` | `str` | ISO 8601 timestamp of the call. |
| `provider` | `str` | LLM backend used (e.g., `openai`, `anthropic`). |
| `model` | `str` | Specific model identifier (e.g., `gpt-4o`). |
| `prompt_tokens` | `int` | Input tokens sent. |
| `completion_tokens` | `int` | Output tokens received. |
| `duration_ms` | `int` | Wall-clock latency in milliseconds. |
| `cost_usd` | `float` | Exact cost of this specific call. |
| `command` | `str` | The operation that triggered the call (e.g., `run`, `heal`). |
| `session_id` | `str` | The engine session UUID. |
| `success` | `bool` | `True` if the provider returned a valid response. |
| `cache_hit_tokens` | `int` | Tokens served from the provider prompt cache. |
| `cache_write_tokens` | `int` | Tokens written to the provider prompt cache. |
| `web_search_calls` | `int` | Number of web searches triggered during this call. |
| `web_search_cost` | `float` | Cost of the web searches for this call. |

## Resetting Statistics

Wipe the slate clean. This deletes all aggregate counters and empties the LLM call history tables.

```python
async with irvin_session() as session:
    success = await session.stats.reset()
    print("Stats wiped" if success else "Reset failed")
```

> 🔴 **Danger:** `reset()` is irreversible. Use it only in test fixtures, CI pipelines, or when starting a fresh billing measurement period. Never call this in a production dashboard backend.

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: aggregate key cannot be empty` | Passed an empty string to `get_aggregate()`. | Provide a valid counter name from the allowed keys list. |
| `ValueError: limit must be at least 1` | Passed `0` or a negative integer to `get_llm_calls()`. | Use a positive integer for pagination limits. |
| `ValueError: offset cannot be negative` | Passed a negative integer to `get_llm_calls()`. | Use `0` or a positive integer for pagination offsets. |
| `IrvinBaseError: Stats manager unavailable` | The SQLite backend failed to initialize. | Check `session.health()` to verify subsystem status. |

## Full Reference

```python
class StatsAPI:
    async def get_summary(self) -> dict[str, Any]: ...
    
    async def get_aggregate(self, key: str) -> int: ...
    
    async def get_llm_calls(
        self,
        limit: int | None = None,
        offset: int | None = None,
    ) -> list[dict[str, Any]]: ...
    
    async def reset(self) -> bool: ...
```

## Production Checklist

Before wiring the Stats API into your billing or observability pipelines, verify these items:

* [ ] You poll `get_summary()` on a cron job to feed your internal cost dashboards.
* [ ] You paginate through `get_llm_calls()` using `limit` and `offset` to avoid memory spikes on long-running sessions.
* [ ] You track `total_cost_usd` and trigger alerts before hitting your `session_budget_usd` limit.
* [ ] You monitor `fallbacks_triggered` to detect when the compression pipeline is failing to preserve semantic integrity.
* [ ] You never call `reset()` outside of isolated test environments or explicit tenant offboarding.

## What to read next

* [Telemetry API](telemetry.md): Push these stats to Prometheus and track live circuit breaker transitions.
* [License API](license.md): Check your Pro tier quota against the `premium_requests_used` aggregate counter.
* [Engine](engine.md): Understand how the `session_budget_usd` configuration enforces hard limits based on these exact cost metrics.
