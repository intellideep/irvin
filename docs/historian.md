# Historian

The Historian indexes your Git timeline with semantic embeddings. It tracks which files and symbols each commit touched, so you can ask natural-language questions about your code's evolution and get narrative answers.

You use it to understand why a module changed, trace a symbol across months of commits, or surface the reasoning behind a past decision.

## Quickstart

Open a session and ask the Historian a question about your codebase history.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        result = await session.historian.query_narrative(
            "Why did we switch from JWT to session cookies?",
            top_k=5,
        )
        print(result.narrative)

asyncio.run(main())
```

The Historian searches indexed commits, ranks them by semantic similarity, and generates a human-readable summary of the evolution.

> 🟢 **Tip:** The Historian indexes asynchronously in the background. Very recent commits may take a few seconds to appear in queries. Check `indexed_commits_count()` to verify indexing progress.

## Natural language queries

Ask any question about your codebase history. The Historian returns both a narrative summary and the raw commit entries that fed it.

```python
async with irvin_session() as session:
    result = await session.historian.query_narrative(
        "How has the authentication module evolved?",
        top_k=10,
    )

    print(result.narrative)
    print(f"Sources: {result.count} commits")

    for entry in result.entries:
        print(f"{entry.commit_hash[:8]}  {entry.author}  {entry.message[:60]}")
```

### Parameters

| Parameter | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `query` | `str` | *(required)* | Natural-language question about code history. Must be non-empty. |
| `top_k` | `int` or `None` | `10` | Maximum commits to include in the narrative. Must be `>= 1`. |

### Returns

A `HistorianQueryResult` dataclass with the following fields:

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `query` | `str` | The original question you asked. |
| `narrative` | `str` | Generated natural-language summary. |
| `entries` | `list[HistorianEntry]` | Commits that fed the narrative. |
| `count` | `int` | Total commits considered. |

> 🟢 **Tip:** Use `.to_dict()` on the result if you need the raw dictionary form for JSON serialization or API responses.

## File history

Trace every commit that touched a specific file. Returns commits newest-first.

```python
async with irvin_session() as session:
    entries = await session.historian.get_file_history(
        "src/auth.py",
        top_k=20,
    )

    for entry in entries:
        print(f"{entry.commit_hash[:8]}  {entry.timestamp}  {entry.message[:50]}")
```

### Parameters

| Parameter | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `file_path` | `str` | *(required)* | Path relative to the workspace root. Must be non-empty. |
| `top_k` | `int` or `None` | `20` | Maximum commits to return. Must be `>= 1`. |

### Returns

A `list[HistorianEntry]` sorted by timestamp descending (newest first).

## Symbol history

Track how a specific function, class, or variable evolved over time. Matching is case-insensitive across commit messages and extracted symbol lists.

```python
async with irvin_session() as session:
    entries = await session.historian.get_symbol_history(
        "authenticate_user",
        top_k=10,
    )

    for entry in entries:
        symbols = ", ".join(entry.symbols_changed[:3])
        print(f"{entry.commit_hash[:8]}  [{symbols}]  {entry.message[:40]}")
```

### Parameters

| Parameter | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `symbol_name` | `str` | *(required)* | The symbol to trace (function, class, variable). Must be non-empty. |
| `top_k` | `int` or `None` | `20` | Maximum commits to return. Must be `>= 1`. |

### Returns

A `list[HistorianEntry]` sorted by timestamp descending (newest first).

## Index introspection

```python
async with irvin_session() as session:
    count = session.historian.indexed_commits_count()
    print(f"Historian has indexed {count} commits")
    
    if count == 0:
        print("Either the indexer hasn't started or the repo has no history.")
```

A count of zero means either the indexer has not processed commits yet or the repository has no history.

## Data Models

### HistorianEntry

A single commit entry from the historian timeline.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `commit_hash` | `str` | Full SHA of the commit. |
| `timestamp` | `int` | Unix timestamp in seconds. |
| `author` | `str` | Commit author name. |
| `message` | `str` | Full commit message. |
| `symbols_changed` | `list[str]` | Functions or classes touched by the commit. |
| `files_changed` | `list[str]` | Files touched by the commit. |
| `narrative` | `str` | Extracted reasoning for the change. |

Use `.to_dict()` on any entry if you need the raw dictionary form.

### HistorianQueryResult

Aggregated result from a historian narrative query.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `query` | `str` | The original natural-language question. |
| `narrative` | `str` | Generated summary combining commit messages, symbols, and temporal patterns. |
| `entries` | `list[HistorianEntry]` | Raw commit entries that contributed to the narrative. |
| `count` | `int` | Number of entries that fed the narrative. |

Use `.to_dict()` on the result if you need the raw dictionary form.

> 🟢 **Tip:** The `build_narrative()` method is retained for backward compatibility. New code should access the `narrative` attribute directly.

## Common errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: query cannot be empty` | Passed an empty string to `query_narrative`. | Provide a meaningful natural-language question. |
| `IrvinValidationError: top_k must be at least 1` | Passed zero or a negative integer. | Use a positive integer for result limits. |
| `IrvinValidationError: file_path cannot be empty` | Passed an empty path to `get_file_history`. | Provide a path relative to the workspace root. |
| `IrvinValidationError: symbol_name cannot be empty` | Passed an empty string to `get_symbol_history`. | Provide the symbol name you want to trace. |
| `IrvinInternalError: Unexpected result type` | FFI returned an unexpected payload shape. | Check engine health with `session.health()`. |

## Full reference

```python
class HistorianAPI:
    async def query_narrative(
        self,
        query: str,
        top_k: int | None = None,
    ) -> HistorianQueryResult: ...

    async def get_file_history(
        self,
        file_path: str,
        top_k: int | None = None,
    ) -> list[HistorianEntry]: ...

    async def get_symbol_history(
        self,
        symbol_name: str,
        top_k: int | None = None,
    ) -> list[HistorianEntry]: ...

    def indexed_commits_count(self) -> int: ...  
```

## Production checklist

Before relying on the Historian for compliance or auditing workflows, verify:

* [ ] You combine `get_file_history` with the Risk API to audit protected file changes.
* [ ] You embed narrative outputs into PR descriptions or incident postmortems.
* [ ] You understand that the Historian indexes asynchronously, so very recent commits may not appear immediately.
* [ ] You pair symbol history queries with the Code Graph to trace downstream impact of historical changes.
* [ ] You monitor `indexed_commits_count()` in long-running daemons to detect stalled indexers.
* [ ] You use `.to_dict()` when piping Historian data into external analytics or JSON APIs.

## What to read next

* [Changelog](changelog.md): Auto-generated documentation for every Irvin-driven change, complementary to Git history.
* [Code Graph](graph.md): Pair historical queries with structural dependency analysis.
* [Risk API](risk.md): Evaluate proposed changes against the historical context the Historian provides.
* [Session API](session.md): Understand how the session exposes the historian alongside every other infrastructure tool.
