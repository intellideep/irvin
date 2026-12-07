# Types

The Types module holds every dataclass and enum exchanged with the Rust engine. These are pure data shapes. They carry no side effects, perform no I/O, and never boot the engine. 

You use them to safely parse raw JSON payloads from the FFI boundary into strict Python objects with IDE autocomplete.

## Quickstart

Parse a raw dictionary from the engine into a typed dataclass.

```python
from irvin.types import HealthStatus, MemoryPriority

# 1. Receive raw JSON from the Rust engine
raw_payload = {
    "status": "running",
    "is_operational": True,
    "graph_available": True
}

# 2. Parse it into a typed object
health = HealthStatus.from_json(raw_payload)

# 3. Use typed properties safely
if health.is_operational:
    print("Engine is ready.")
```

Every `from_dict` and `from_json` method is lenient. Missing fields fall back to safe defaults instead of raising exceptions. This guarantees your application never crashes when the Rust layer changes its payload shape.

## Core Enums

Enums represent closed sets of states. Use them to validate inputs and interpret status codes.

### MemoryPriority

Controls the similarity threshold for memory retrieval.

| Value | Purpose |
| :--- | :--- |
| `CRITICAL` | Bypasses similarity thresholds. Always returned in search results. |
| `HIGH` | Requires moderate semantic similarity. |
| `NORMAL` | Default for user preferences and past corrections. |
| `LOW` | Requires very high similarity. Used for historical edge cases. |

*Use the `MemoryPriority.coerce(value)` class method to safely resolve arbitrary strings into enum members, falling back to `NORMAL` for unknown inputs.*

### LoopStatus

Tracks the lifecycle of an autonomous execution loop.

| Value | Terminal? | Purpose |
| :--- | :--- | :--- |
| `IDLE` | No | Loop is created but not started. |
| `RUNNING` | No | Loop is actively executing iterations. |
| `PAUSED` | No | Loop is paused by the user. |
| `COMPLETED` | Yes | Loop reached its convergence threshold. |
| `FAILED` | Yes | Loop exhausted retries or hit a fatal error. |
| `CANCELLED` | Yes | Loop was explicitly aborted. |

*Use the `is_terminal` and `is_active` properties to quickly check loop states in conditional logic.*

### RiskTier

Classification buckets for code mutation risk scores (0 to 100).

| Value | Workflow |
| :--- | :--- |
| `LOW` | Auto-approve. Safe for autonomous commits. |
| `MEDIUM` | Smart approval. May require confirmation. |
| `HIGH` | Explicit approval required. Blocks auto-merge. |
| `CRITICAL` | Approval plus written justification required. |

### ToolChoice

Strategy the LLM should follow for function calling.

| Value | Purpose |
| :--- | :--- |
| `AUTO` | Model decides freely whether to call a tool. |
| `NONE` | Disables tool calling entirely. |
| `required(name)` | Static method that forces the model to invoke a specific tool. |

## Subsystem Dataclasses

These dataclasses model structured records returned by specific engine subsystems. 

### Compression & Memory

```python
from irvin.types import CompressionResult, MemoryEntry

# Parse a compression pipeline result
result = CompressionResult.from_json(raw_compression)
if result.is_high_integrity:
    print(f"Saved {result.tokens_saved} tokens safely.")

# Parse a memory entry with defensive priority coercion
entry = MemoryEntry.from_dict(raw_memory)
print(f"Priority: {entry.priority.value}")
```

`CompressionResult` exposes `original_tokens`, `compressed_tokens`, `compression_ratio`, and `integrity_score`. The `is_high_integrity` property returns true when the verifier scores the result above 0.80. Note that it uses `from_json` to accept both raw strings and dictionaries.

`MemoryEntry` exposes `id`, `content`, `tags`, and `created_at`. The `priority` field automatically coerces unknown strings into `NORMAL` to prevent deserialization crashes.

### Code Intelligence

```python
from irvin.types import CodeLocation, Diagnostic

# Parse an LSP diagnostic
diag = Diagnostic.from_dict(raw_diag)
if diag.is_error:
    print(f"Compile error at line {diag.line}: {diag.message}")
elif diag.is_warning:
    print(f"Warning: {diag.message}")

# Parse a code location from FFI or dict
loc = CodeLocation.from_ffi(rust_location_obj)
print(loc.display)  # Outputs: "src/main.rs:42:10"
```

`CodeLocation` maps a symbol to a file, line, and column. The `source` field tells you if it came from `lsp`, `graph`, or `hybrid` search. Use `from_ffi()` to safely construct it directly from Rust PyO3 boundary objects. The `display` property formats it as `file:line:column`.

`Diagnostic` wraps LSP errors and warnings. Use the `is_error` and `is_warning` properties to filter severity levels.

### Execution & Sandboxing

```python
from irvin.types import SandboxOutput, LoopInfo

# Check sandbox execution results
output = SandboxOutput.from_dict(raw_sandbox)
if output.success:
    print(output.stdout)
elif output.seccomp_killed:
    print("Blocked by kernel security policy.")
else:
    print(f"Failed in {output.duration_secs:.2f} seconds.")

# Check loop completion
loop = LoopInfo.from_dict(raw_loop)
if loop.is_complete:
    print(f"Loop finished with {loop.total_tokens_used} tokens.")
```

`SandboxOutput` captures `exit_code`, `stdout`, `stderr`, and `duration_ms`. The `success` property is only true when the exit code is zero and the process was neither timed out nor killed by seccomp. Use `duration_secs` for human-readable timing. Its `to_dict()` method automatically includes the computed `success` boolean.

`LoopInfo` tracks autonomous loop progress. It exposes `current_iteration`, `max_iterations`, and a `progress` float between 0.0 and 1.0. Use `is_complete` to check if the loop has reached a terminal status.

### Risk & Licensing

```python
from irvin.types import RiskAssessment, LicenseInfo

# Evaluate a risk assessment
risk = RiskAssessment.from_dict(raw_risk)
if risk.is_critical:
    print(f"Blast radius: {risk.blast_radius} nodes.")

# Check license features
license_info = LicenseInfo.from_dict(raw_license)
if license_info.is_pro and license_info.has_feature("telemetry"):
    print("OTLP export is unlocked.")
```

`RiskAssessment` contains the composite `score`, the `tier` enum, `blast_radius`, and `guardian_violations`. Use `is_critical` to quickly check for the highest risk tier.

`LicenseInfo` tracks the active `tier`, `fingerprint`, and `features` list. The `has_feature` method performs case-insensitive matching. Use `is_pro` to verify the license is valid and above the free tier.

### Search & History

```python
from irvin.types import SearchResult, HistorianQueryResult

# Parse hybrid search results
search = SearchResult.from_dict(raw_search)
print(f"Score: {search.score} | File: {search.chunk.file_path}")

# Parse historian timeline queries
history = HistorianQueryResult.from_dict(raw_history)
print(history.narrative)
# Or use the backward-compatible method:
print(history.build_narrative())
```

`SearchResult` wraps a `SearchChunk` with fused `score`, raw `bm25_score`, and `vector_score`. The `formatted_context` string is pre-expanded through the code graph and ready to paste into an LLM prompt.

`HistorianQueryResult` contains the generated `narrative` string and a list of `HistorianEntry` objects detailing the commits that shaped the code.

### Models & Web Search

```python
from irvin.types import ModelInfo, WebSearchConfig, WebSearchResult

# Check model capabilities and pricing
model = ModelInfo.from_dict(raw_model)
if model.supports_cache:
    print(f"Cache read cost: ${model.cache_read_cost_per_1m}/1M tokens")

# Configure and parse web search
config = WebSearchConfig.from_dict(raw_config)
search_results = WebSearchResult.from_dict(raw_search_results)
print(f"Found {search_results.total_results} results.")
```

`ModelInfo` exposes LLM metadata including context limits, capabilities (`supports_tools`, `supports_vision`, etc.), and pricing per 1M tokens. Use `supports_cache` to check if prompt caching costs are defined.

`WebSearchConfig` controls provider-level web search behavior, including `max_results`, `sources`, and geo-`location`.

`WebSearchResult` aggregates the raw `results` list, normalized `citations` for attribution, and the provider-reported `total_results` count.

### LLM & Tool Calling

```python
from irvin.types import ToolCall, Tool, ToolChoice

# Parse a tool call from the LLM
call = ToolCall.from_dict({"id": "call_123", "name": "git_commit", "arguments": '{"message": "fix"}'})
args = call.parse_arguments()
print(args["message"])

# Define a tool schema
tool = Tool.from_dict(raw_tool_schema)
json_schema = tool.to_json()

# Force a specific tool
forced = ToolChoice.required("git_commit")
```

`ToolCall` wraps the raw JSON string from the LLM. Use `parse_arguments()` to decode it into a dictionary. It raises `ValueError` if the LLM hallucinates invalid JSON.

`Tool` defines the JSON Schema sent to the LLM for function registration. Use `to_json()` to serialize the parameters schema directly to a string.

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `TypeError: expects a dict` | Passed a string or list to a `from_dict` method. | Use `from_json` for raw strings, or parse the JSON first. |
| `ValueError: invalid JSON arguments` | The LLM returned malformed JSON in a `ToolCall`. | Catch the `ValueError` and prompt the LLM to retry with valid JSON. |
| `AttributeError` | Accessing a field that doesn't exist on the dataclass. | Check the Full Reference below for exact property names. |

## Full Reference

```python
# Enums
class MemoryPriority(str, Enum): ...
class LoopStatus(str, Enum): ...
class RiskTier(str, Enum): ...
class ToolChoice(str, Enum): ...

# Dataclasses
class CompressionResult: ...
class MemoryEntry: ...
class HealthStatus: ...
class CodeLocation: ...
class Diagnostic: ...
class SandboxOutput: ...
class LoopInfo: ...
class RiskAssessment: ...
class LicenseInfo: ...
class SearchChunk: ...
class SearchResult: ...
class HistorianEntry: ...
class HistorianQueryResult: ...
class ModelInfo: ...
class WebSearchConfig: ...
class WebSearchResult: ...
class ToolCall: ...
class Tool: ...
```

> 🟢 **Tip:** `SwarmReport` is re-exported from this module for backward compatibility. The actual runtime class lives in `irvin.agent`. Import it from there to avoid circular dependency warnings in strict linters.

## Production Checklist

Before wiring these types into your production orchestration layer, verify these items:

* [ ] You use `from_dict` and `from_json` to parse FFI payloads instead of manual dictionary lookups or `**kwargs` unpacking.
* [ ] You rely on the lenient parsing behavior to absorb minor Rust payload changes without crashing.
* [ ] You use the `is_error`, `is_warning`, `is_terminal`, `is_active`, and `is_high_integrity` properties to write clean conditional logic.
* [ ] You catch `ValueError` when calling `ToolCall.parse_arguments()` to handle LLM hallucinations gracefully.
* [ ] You import `SwarmReport` directly from `irvin.agent` in new code to satisfy strict type checkers.

## What to read next

* [Agent API](agent.md): See how these dataclasses are used to construct agent specifications and parse execution reports.
* [Session API](session.md): Understand how the context manager yields infrastructure tools that return these exact typed objects.
* [Exceptions](exceptions.md): Learn how the engine maps generic Python errors into the strict Irvin exception hierarchy.
