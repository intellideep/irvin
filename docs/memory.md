# Memory

The Memory API stores long-term semantic knowledge. Every entry is embedded into a vector space and retrieved by cosine similarity against your queries.

You use it to teach your agents user preferences, past corrections, rejected patterns, and architectural decisions that persist across sessions.

## Quickstart

Open a session, index a preference, and recall it later.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # Store a preference
        await session.memory.index(
            content="Always use async/await for database calls, never synchronous drivers",
            priority="high",
            tags=["python", "database", "async"],
            explanation="User rejected sync DB drivers in previous PR review",
        )

        # Recall it by semantic query
        results = await session.memory.search(
            query="how should we connect to the database?",
            top_k=5,
        )

        for entry in results:
            print(f"[{entry.priority.value}] {entry.content[:80]}")

asyncio.run(main())
```

The embedder runs automatically on every `index()` call. The entry is queryable within milliseconds.

## Indexing memories

Every memory needs content and a priority. Tags and explanation are optional but highly recommended for debugging and filtering.

```python
await session.memory.index(
    content="Never use eval() in production code paths",
    priority="critical",
    tags=["security", "python"],
    explanation="Hard rule from security audit 2024-Q3",
)
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `content` | `str` | Yes | — | The text to remember. Must be non-empty. Embedded into a vector automatically. |
| `priority` | `str` | No | `"normal"` | Retrieval threshold. One of `"critical"`, `"high"`, `"normal"`, `"low"`. Critical entries bypass similarity thresholds. |
| `tags` | `list[str]` or `None` | No | `None` | Categorization labels for filtering. Stored as-is, case-sensitive. |
| `explanation` | `str` or `None` | No | `None` | Human-readable reason this memory was created. Shown in the memory ledger during retrieval. |

### Priority levels

| Priority | Similarity threshold | Use case |
| :--- | :--- | :--- |
| `critical` | Bypassed (always returned) | Security rules, hard constraints, regulatory requirements |
| `high` | Moderate similarity | User preferences, coding standards, architectural decisions |
| `normal` | Standard similarity | Past corrections, general knowledge, context notes |
| `low` | Very high similarity | Historical context, deprecated patterns, edge cases |

Invalid priority strings raise `IrvinValidationError` before reaching the storage layer.

## Searching memories

Semantic search ranks entries by a composite score: cosine similarity plus recency weight plus access frequency plus priority boost.

```python
results = await session.memory.search(
    query="authentication token validation",
    top_k=10,
    file_path="src/auth.py",
)

for entry in results:
    print(f"ID: {entry.id}")
    print(f"Content: {entry.content}")
    print(f"Priority: {entry.priority.value}")  # MemoryPriority enum
    print(f"Tags: {entry.tags}")
    print(f"Created: {entry.created_at}")
    print("---")
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `query` | `str` | Yes | — | Natural-language search string. Embedded into a vector for cosine matching. Must be non-empty. |
| `top_k` | `int` or `None` | No | `10` | Maximum number of results. Must be at least `1`. |
| `file_path` | `str` or `None` | No | `None` | Scope the search to entries tagged with this file, plus global entries. Path is relative to the workspace root. |

### Returns

A `list[MemoryEntry]` containing all matching entries ranked by relevance.

### The MemoryEntry dataclass

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `id` | `str` | Unique identifier of the memory entry. |
| `content` | `str` | The stored text. |
| `priority` | `MemoryPriority` | Priority level enum (`critical`, `high`, `normal`, `low`). Use `.value` for the string form. |
| `tags` | `list[str]` | Categorization labels. |
| `created_at` | `int` | Unix timestamp (seconds) when the entry was indexed. |

Use `.to_dict()` on any entry if you need the raw dictionary form for JSON serialization.

> 🟢 **Tip:** The `priority` field is a `MemoryPriority` enum. Access the string value via `entry.priority.value`, or compare directly with `entry.priority == MemoryPriority.CRITICAL`.

## Statistics

Inspect the size and health of the memory index.

```python
async with irvin_session() as session:
    await session.memory.index(content="test", priority="normal")

    stats = session.memory.stats()

    print(f"Active entries: {stats.memory_count}")
    print(f"Inactive entries: {stats.memory_inactive}")
    print(f"Total retrievals: {stats.total_accesses}")
    print(f"Active ratio: {stats.active_ratio:.1%}")
    print(f"Total entries: {stats.total_entries}")
```

### The MemoryStats dataclass

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `memory_count` | `int` | Number of active (non-decayed) entries. |
| `memory_inactive` | `int` | Number of entries that fell below the relevance threshold. |
| `total_accesses` | `int` | Cumulative retrieval count across all entries. |

### Computed properties

| Property | Returns | Purpose |
| :--- | :--- | :--- |
| `total_entries` | `int` | Sum of active and inactive entries. |
| `active_ratio` | `float` | Fraction of entries that are active (0.0 to 1.0). Returns 0.0 when no entries exist. |

Use `.to_dict()` if you need the raw dictionary form.

## Clearing all memories

This is a destructive operation. It removes every entry from both the in-memory cache and the persisted store.

```python
success = await session.memory.clear_all()
print("Cleared" if success else "Failed to clear")
```

> 🔴 **Danger:** `clear_all()` is irreversible. Use it only in test fixtures, CI pipelines, or when resetting a workspace between tenants.

## Availability check

Verify the memory indexer initialized correctly before running queries. This method is **synchronous**.

```python
if session.memory.is_available():
    results = await session.memory.search("deployment strategy")
else:
    print("Memory subsystem unavailable. Check engine health.")
```

Returns `False` when the embedder failed to load or the storage backend is unreachable.

## Common errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: content cannot be empty` | Passed `""` or whitespace to `index()`. | Provide meaningful text content. |
| `IrvinValidationError: Invalid priority 'urgent'` | Used a priority outside the four allowed values. | Stick to `critical`, `high`, `normal`, or `low`. |
| `IrvinValidationError: query cannot be empty` | Passed an empty string to `search()`. | Provide a semantic search query. |
| `IrvinValidationError: top_k must be at least 1` | Passed `0` or a negative integer. | Use a positive integer for result limits. |
| `IrvinInternalError: Expected list from memory search` | The Rust layer returned an unexpected payload shape. | Check engine health with `session.health()`. |

## Full reference

```python
class MemoryAPI:
    async def index(
        self,
        content: str,
        priority: str = "normal",
        tags: list[str] | None = None,
        explanation: str | None = None,
    ) -> bool: ...

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        file_path: str | None = None,
    ) -> list[MemoryEntry]: ...

    def stats(self) -> MemoryStats: ...  

    async def clear_all(self) -> bool: ...

    def is_available(self) -> bool: ...  

@dataclass
class MemoryStats:
    memory_count: int
    memory_inactive: int
    total_accesses: int

    @property
    def total_entries(self) -> int: ...

    @property
    def active_ratio(self) -> float: ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryStats: ...

    def to_dict(self) -> dict[str, Any]: ...
```

## Production checklist

Before shipping memory-driven agents to production, verify:

* [ ] You use `critical` priority for security rules and hard constraints that must never be forgotten.
* [ ] You populate `tags` consistently so downstream filtering and dashboards work.
* [ ] You write meaningful `explanation` strings so team members understand why a memory exists when reading the ledger.
* [ ] You scope searches with `file_path` when the agent is working on a specific module to avoid irrelevant context.
* [ ] You check `is_available()` before running memory queries in CI/CD environments where the embedder might not load.
* [ ] You never call `clear_all()` outside of test fixtures or explicit workspace resets.
* [ ] You use `entry.priority.value` when serializing `MemoryEntry` objects to JSON or displaying in logs.

## What to read next

* [Engrams](engram.md): The biological memory system with emotional valence and Ebbinghaus decay, complementary to this semantic memory.
* [Agents](agent.md): See how agents get their own scoped memory view that isolates their knowledge from other agents.
* [Skills](skills.md): The continuous learning subsystem that synthesizes reusable patterns from successful memory-guided interactions.
* [Session API](session.md): Understand how the session exposes memory alongside every other infrastructure tool.
