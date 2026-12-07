# Search

The Search API retrieves code snippets using a hybrid pipeline. It combines lexical matching (BM25), semantic vector similarity, and code graph expansion. 

You use it to find relevant functions, classes, and files to inject into LLM prompts, or to power developer-facing search features. The engine ranks results by a fused score and returns them with formatted context blocks ready for immediate use.

## Quickstart

Open a session, run a hybrid search, and read the formatted context.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        results = await session.search.hybrid_search(
            query="JWT token validation",
            top_k=3
        )

        for result in results:
            print(f"Score: {result.score:.4f} | {result.chunk.file_path}")
            print(result.formatted_context)
            print()

asyncio.run(main())
```

The engine parses your query, searches the vector and lexical indexes in parallel, expands the results through the code graph, and returns structured Python objects.

## Tuning the Search

The `hybrid_search` method gives you precise control over how the engine ranks and expands results.

```python
async with irvin_session() as session:
    results = await session.search.hybrid_search(
        query="database connection pooling",
        top_k=5,
        alpha=0.7,
        depth=3
    )
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `query` | `str` | Yes | — | The search string. Embedded into a vector and matched lexically. Must be non-empty. |
| `top_k` | `int` | No | `10` | Maximum number of results to return. Must be at least `1`. |
| `alpha` | `float` | No | `0.5` | Weighting between lexical and semantic search. `0.0` is pure BM25 (exact text). `1.0` is pure vector (conceptual meaning). |
| `depth` | `int` | No | `2` | How many hops to walk the code graph from each matched node. Higher values pull in more related callers and callees. |
| `type_filter` | `str` or `None` | No | `None` | Restrict results to a specific entity type (`function`, `class`, `file`, `import`). |

### The alpha parameter

Tune `alpha` based on what your agent or user is looking for.

| Alpha Value | Best For |
| :--- | :--- |
| `0.0` to `0.3` | Finding exact variable names, specific error strings, or precise function signatures. |
| `0.4` to `0.6` | General code navigation and balanced retrieval. |
| `0.7` to `1.0` | Conceptual queries like "how do we handle payments" or "authentication logic". |

### The type filter

Pass one of these exact strings to `type_filter` to restrict the results:

* `function`
* `class`
* `file`
* `import`

Omit the parameter (or pass `None`) to include all entity types.

```python
# Only return class definitions related to the database
results = await session.search.hybrid_search(
    query="database models",
    type_filter="class"
)
```

## The SearchResult Object

Every result contains the raw scores, the matched code chunk, and a pre-formatted context string.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `chunk` | `SearchChunk` | The actual code entity (content, file path, line numbers, symbol name). |
| `score` | `float` | The final fused relevance score combining BM25 and vector signals. |
| `bm25_score` | `float` | The raw lexical match score. |
| `vector_score` | `float` | The raw cosine similarity score. |
| `formatted_context` | `str` | The chunk wrapped in a graph-expanded context block. Ready to paste directly into an LLM system prompt. |

Use `.to_dict()` on any result if you need the raw dictionary form for JSON serialization.

### The SearchChunk object

Each chunk corresponds to a semantic unit extracted from the code graph.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `content` | `str` | The source code content of the chunk. |
| `file_path` | `str` | Path relative to the workspace root. |
| `start_line` | `int` | First line of the chunk in the file. |
| `end_line` | `int` | Last line of the chunk in the file. |
| `symbol` | `str` or `None` | Named code entity (function, class name) when available. |
| `chunk_type` | `str` | Entity type mirroring the graph's EntityType (e.g., `function`, `class`, `file`). |

### Inspecting the chunk

```python
for result in results:
    chunk = result.chunk
    print(f"File: {chunk.file_path}")
    print(f"Lines: {chunk.start_line} to {chunk.end_line}")
    print(f"Symbol: {chunk.symbol or 'raw block'}")
    print(f"Type: {chunk.chunk_type}")
    print(f"Content preview: {chunk.content[:80]}...")
```

## Managing the Index

The search index builds automatically when the engine starts. However, when your agents edit files, you must update the index so subsequent searches see the new code.

### Incremental updates

Use `index_file` after an agent modifies a specific file. It extracts chunks, computes embeddings, and persists them to disk immediately.

```python
async with irvin_session() as session:
    # Agent edits the file...
    await session.lsp.apply_diff(diff_text)
    
    # Update the search index for just that file
    chunks_added = await session.search.index_file("src/auth.py")
    print(f"Indexed {chunks_added} new chunks")
```

### Full rebuilds

Use `rebuild_index` when you clone a new repository, switch branches, or suspect the index is corrupted. This is an expensive operation that re-indexes every file in the workspace.

```python
async with irvin_session() as session:
    # Returns an IndexStats dataclass directly
    stats = await session.search.rebuild_index()
    
    print(f"Indexed {stats.chunks_indexed} chunks")
    print(f"Across {stats.files_indexed} files")
    print(f"Took {stats.build_time_ms} ms")
```

### The IndexStats dataclass

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `chunks_indexed` | `int` | Number of semantic chunks created during the build. |
| `files_indexed` | `int` | Number of files processed. |
| `build_time_ms` | `int` | Total build time in milliseconds. |

Use `.to_dict()` if you need the raw dictionary form.

### Checking index health

Verify the index state before running critical autonomous loops. These methods are **synchronous** — they read in-memory counters without crossing the async boundary.

```python
async with irvin_session() as session:
    chunks = session.search.indexed_chunks_count()
    symbols = session.search.indexed_symbols_count()
    print(f"Index ready: {chunks} chunks, {symbols} symbols")
    
    if chunks == 0:
        print("Index is empty. Running full rebuild...")
        await session.search.rebuild_index()
```

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: query cannot be empty` | Passed an empty string or whitespace to the search method. | Provide a meaningful search query. |
| `IrvinValidationError: alpha must be between 0.0 and 1.0` | Passed an alpha weight outside the valid range. | Clamp your alpha float between `0.0` and `1.0`. |
| `IrvinValidationError: depth cannot be negative` | Passed a negative integer for graph expansion. | Use `0` for exact matches only, or positive integers for expansion. |
| `IrvinValidationError: top_k must be at least 1` | Passed `0` or a negative limit. | Use a positive integer for result limits. |
| `IrvinValidationError: file_path cannot be empty` | Passed an empty string to `index_file`. | Provide a valid path relative to the workspace root. |
| `IrvinBaseError: Search index unavailable` | The embedder or code graph failed to initialize. | Check `session.health()` and ensure ONNX models are downloaded. |

## Full Reference

```python
class SearchAPI:
    async def hybrid_search(
        self,
        query: str,
        top_k: int = 10,
        alpha: float = 0.5,
        depth: int = 2,
        type_filter: str | None = None,
    ) -> list[SearchResult]: ...

    async def index_file(self, file_path: str) -> int: ...

    def indexed_chunks_count(self) -> int: ...  

    def indexed_symbols_count(self) -> int: ...  

    async def rebuild_index(self) -> IndexStats: ...

@dataclass
class SearchResult:
    chunk: SearchChunk
    score: float
    bm25_score: float
    vector_score: float
    formatted_context: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchResult: ...

    def to_dict(self) -> dict[str, Any]: ...

@dataclass
class SearchChunk:
    content: str
    file_path: str
    start_line: int
    end_line: int
    symbol: str | None = None
    chunk_type: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchChunk: ...

    def to_dict(self) -> dict[str, Any]: ...

@dataclass
class IndexStats:
    chunks_indexed: int = 0
    files_indexed: int = 0
    build_time_ms: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexStats: ...

    def to_dict(self) -> dict[str, Any]: ...
```

## Production Checklist

Before relying on the search index for autonomous agent planning, verify these items:

* [ ] You call `index_file()` immediately after an agent applies a diff, ensuring the next search sees the updated code.
* [ ] You tune the `alpha` parameter based on the specific agent's role (e.g., higher alpha for planning agents, lower alpha for strict refactoring agents).
* [ ] You use `formatted_context` directly in your LLM prompts instead of manually concatenating file contents.
* [ ] You handle `IrvinValidationError` gracefully if user-supplied search queries might be empty.
* [ ] You check `indexed_chunks_count()` before starting autonomous loops to confirm the index is populated.
* [ ] You use `.to_dict()` when piping search results into external analytics or JSON APIs.
* [ ] You call `rebuild_index()` after major Git operations (branch switches, rebases) to keep the index consistent.

## What to read next

* [Code Graph](graph.md): Understand the underlying graph structure that powers the `depth` expansion in search results.
* [LSP API](lsp.md): Combine search results with exact definition and reference mapping.
* [Memory API](memory.md): Learn how the semantic vector engine powers both code search and long-term memory retrieval.
* [Session API](session.md): Understand how the session exposes the search API alongside every other infrastructure tool.
