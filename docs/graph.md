# Code Graph

The code graph maps your repository as a directed network. Nodes are files, classes, and functions. Edges represent imports, function calls, and inheritance. 

You use it to trace dependencies, measure the blast radius of a change, discover related code without relying on fragile regex searches, and resolve symbol definitions and references through hybrid LSP + graph resolution.

## Quickstart

Open a session, index your repository, query a specific symbol's dependencies, resolve a definition, and turn on live file watching.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # Bootstrap the graph from existing files
        indexed = await session.graph.index_repository()
        print(f"Indexed {indexed} files into the code graph")

        # Find everything connected to PaymentGateway
        nodes = await session.graph.query(
            seeds=["PaymentGateway"], 
            depth=2
        )
        
        for node in nodes:
            print(f"{node.entity_type}: {node.name} in {node.file_path}")

        # Resolve a symbol definition via hybrid LSP + graph lookup
        location = await session.graph.find_definition(
            symbol="validate_signature",
            from_file="src/webhooks/stripe.py",
        )
        if location:
            print(f"Defined at {location.display}")

        # Turn on live disk watching for future changes
        watching = await session.graph.start_watching()
        print(f"Live watcher active: {watching}")

asyncio.run(main())
```

The engine walks your workspace, parses every supported file with tree-sitter, builds the dependency graph, resolves the seeds, traverses the graph, and returns the subgraph. The watcher keeps the index synced with your disk automatically going forward.

## Indexing the Repository

The code graph starts empty on every engine launch because the default in-memory storage is non-persistent. The file watcher only detects changes that happen *after* it starts, so it cannot bootstrap the graph from pre-existing files.

Call `index_repository()` once before running any queries to populate the graph from your current codebase.

```python
async with irvin_session() as session:
    # Index all supported languages (default)
    count = await session.graph.index_repository()
    print(f"Indexed {count} files")

    # Index only specific languages for faster startup
    count = await session.graph.index_repository(
        extensions=["py", "rs"]
    )
    print(f"Indexed {count} Python and Rust files")
```

### Supported languages

When `extensions` is `None`, the indexer walks the workspace and parses every file matching these extensions:

| Extension | Language | Parser |
| :--- | :--- | :--- |
| `.py` | Python | tree-sitter-python |
| `.js`, `.jsx` | JavaScript | tree-sitter-javascript |
| `.ts`, `.tsx` | TypeScript | tree-sitter-typescript |
| `.vue` | Vue SFC | tree-sitter-typescript/javascript |
| `.java` | Java | tree-sitter-java |
| `.go` | Go | tree-sitter-go |
| `.rs` | Rust | tree-sitter-rust |
| `.cpp`, `.c` | C/C++ | Regex fallback |

### When to call it

* **Short-lived scripts:** Call `index_repository()` at the start of every session.
* **Long-running daemons:** Call it once at startup, then rely on `start_watching()` for incremental updates.
* **CI/CD pipelines:** Call it before running risk assessments or blast radius calculations.

The indexer skips common noise directories automatically: `.git`, `node_modules`, `target`, `venv`, `__pycache__`, and any directory starting with a dot.

## Symbol Resolution

The graph exposes hybrid symbol resolution that combines LSP, Code Graph, and semantic search strategies. The LSP path is tried first with a timeout; on miss or timeout, the resolver falls back to the Code Graph.

### Find definition

Locate where a symbol is defined. Pass `from_file` to help resolve relative imports and select the correct language server.

```python
async with irvin_session() as session:
    location = await session.graph.find_definition(
        symbol="PaymentGateway",
        from_file="src/checkout/cart.py",
    )

    if location:
        print(f"File: {location.file_path}")
        print(f"Line: {location.line}, Column: {location.column}")
        print(f"Source: {location.source}")  # "lsp", "graph", or "search"
    else:
        print("Definition not found in codebase")
```

Returns a `CodeLocation` object or `None` when the symbol cannot be located.

### Find references

Discover every place a symbol is referenced across the entire codebase.

```python
async with irvin_session() as session:
    references = await session.graph.find_references(
        symbol="process_refund",
        from_file="src/payments/gateway.py",
    )

    print(f"Found {len(references)} references:")
    for ref in references:
        print(f"  {ref.display}")
```

Returns a list of `CodeLocation` objects. An empty list means no references were found.

> 🟢 **Tip:** `find_definition` and `find_references` use the **HybridResolver** internally. If the LSP server is unavailable or times out, the resolver automatically falls back to Code Graph subgraph expansion, collecting all nodes whose name contains the symbol.

## Subgraph Queries

Find every file, class, and function connected to a starting symbol. The engine performs a breadth-first search from your seeds up to the specified depth.

```python
async with irvin_session() as session:
    # Ensure the graph is populated first
    await session.graph.index_repository()

    nodes = await session.graph.query(
        seeds=["process_refund", "UserModel"],
        depth=3
    )

    functions = [n for n in nodes if n.is_function]
    classes = [n for n in nodes if n.is_class]
    
    print(f"Found {len(functions)} functions and {len(classes)} classes")
```

### Parameters

| Parameter | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `seeds` | `list[str]` | *(required)* | Starting symbol names for the BFS traversal. |
| `depth` | `int` or `None` | `2` | Maximum hops from each seed. Must be `>= 0`. |

### The GraphNode object

Every node represents a distinct code entity. The `query()` method returns fully typed `GraphNode` dataclass instances directly.

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `id` | `str` | Unique internal identifier. |
| `name` | `str` | The symbol name (e.g., `process_refund`). |
| `entity_type` | `str` | `file`, `class`, `function`, or `import`. |
| `file_path` | `str` | Path relative to the workspace root. |
| `line_start` | `int` | Starting line number. |
| `line_end` | `int` | Ending line number. |
| `signature` | `str` | The function or class signature. |
| `is_file` | `bool` *(property)* | `True` when `entity_type == "file"`. |
| `is_function` | `bool` *(property)* | `True` when `entity_type == "function"`. |
| `is_class` | `bool` *(property)* | `True` when `entity_type == "class"`. |

## Hybrid Search

When you do not know the exact symbol name, use hybrid search. It combines lexical matching (BM25) with semantic vector similarity to find the right code locations.

```python
async with irvin_session() as session:
    locations = await session.graph.search(
        query="stripe webhook signature verification",
        top_k=5
    )

    for loc in locations:
        print(f"{loc.display} -> {loc.symbol or 'raw block'}")
```

### Parameters

| Parameter | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `query` | `str` | *(required)* | Natural-language or symbol search string. |
| `top_k` | `int` or `None` | `10` | Maximum results. Must be `>= 1`. |

### The CodeLocation object

Each search result is a `CodeLocation` dataclass.

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `file_path` | `str` | Path relative to the workspace root. |
| `line` | `int` | Line number. |
| `column` | `int` | Column number. |
| `symbol` | `str` or `None` | Symbol name when available. |
| `source` | `str` | Which resolver produced the result (`lsp`, `graph`, `search`). |
| `display` | `str` *(property)* | Formatted `file:line:column` string. |

> 🟢 **Tip:** Graph search is faster and more structurally aware than raw text search. It expands results through the code graph to include callers and callees of the matched symbols.

## Live File Watching

Codebases change constantly. The file watcher listens for disk events (creates, modifies, deletes) and updates the graph index automatically using debouncing to prevent I/O storms.

```python
async with irvin_session() as session:
    # Bootstrap from existing files first
    await session.graph.index_repository()
    
    # Then watch for future changes (default 1.5s debounce)
    success = await session.graph.start_watching()
    
    if not success:
        print("Watcher unsupported on this OS. Relying on manual rebuilds.")
```

### Custom debounce interval

Pass `debounce_seconds` to control how long the watcher waits after a file change before triggering a reindex. Higher values reduce I/O at the cost of slightly stale graph data.

```python
# Wait 3 seconds after each change batch before reindexing
success = await session.graph.start_watching(debounce_seconds=3.0)
```

### Stopping the watcher

When you no longer need live updates, stop the watcher to release filesystem notification resources.

```python
await session.graph.stop_watching()
```

File watching requires OS-level filesystem notifications (inotify on Linux, FSEvents on macOS, ReadDirectoryChanges on Windows). If your environment lacks these, `start_watching()` returns `False` gracefully.

> ⚠️ **Important:** The watcher only detects changes that occur *after* it starts. Always call `index_repository()` before `start_watching()` to ensure pre-existing files are included in the graph.

## Graph Statistics

Measure the size and complexity of your indexed codebase. This is useful for dashboards, telemetry, and understanding how tightly coupled your modules are.

`stats()` is **synchronous** — it reads in-memory counters without crossing the async boundary, so you never need to `await` it.

```python
async with irvin_session() as session:
    await session.graph.index_repository()

    stats = session.graph.stats()
    
    print(f"Total nodes: {stats.nodes}")
    print(f"Total edges: {stats.edges}")
    print(f"Average degree: {stats.average_degree:.2f}")
```

### The GraphStats object

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `nodes` | `int` | Total number of nodes in the graph. |
| `edges` | `int` | Total number of edges (relationships). |
| `average_degree` | `float` *(property)* | Edges per node. `0.0` when the graph is empty. |

A high average degree indicates tightly coupled code where a single change might have a massive blast radius.

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: seeds cannot be empty` | You passed an empty list `[]` to `query`. | Provide at least one valid symbol name string. |
| `IrvinValidationError: depth cannot be negative` | You passed a negative integer for traversal depth. | Use `0` for exact matches, or `1` and higher for expansions. |
| `IrvinValidationError: query cannot be empty` | You passed an empty string to `search`. | Provide a meaningful search query. |
| `IrvinValidationError: top_k must be at least 1` | You requested zero or negative search results. | Pass a positive integer to limit the search results. |
| `IrvinValidationError: symbol cannot be empty` | You passed an empty string to `find_definition` or `find_references`. | Provide a valid symbol name. |
| Query returns empty list | The graph has not been indexed yet. | Call `index_repository()` before querying. |
| Watcher silently returns `False` | The host OS or container lacks filesystem notification APIs. | Fall back to calling `session.search.rebuild_index()` periodically. |

## Full Reference

```python
class GraphAPI:
    # Symbol Resolution (Hybrid LSP + Graph)
    async def find_definition(
        self,
        symbol: str,
        from_file: str | None = None,
    ) -> CodeLocation | None: ...
    
    async def find_references(
        self,
        symbol: str,
        from_file: str | None = None,
    ) -> list[CodeLocation]: ...
    
    # Subgraph Traversal
    async def query(
        self, 
        seeds: list[str], 
        depth: int | None = None,
    ) -> list[GraphNode]: ...
    
    # Statistics
    def stats(self) -> GraphStats: ...
    
    # Indexing
    async def index_repository(
        self, 
        extensions: list[str] | None = None,
    ) -> int: ...
    
    # Hybrid Search
    async def search(
        self, 
        query: str, 
        top_k: int | None = None,
    ) -> list[CodeLocation]: ...
    
    # File Watching
    async def start_watching(
        self,
        debounce_seconds: float | None = None,
    ) -> bool: ...
    
    async def stop_watching(self) -> bool: ...

@dataclass
class GraphNode:
    id: str
    name: str
    entity_type: str
    file_path: str
    line_start: int = 0
    line_end: int = 0
    signature: str = ""
    
    @property
    def is_file(self) -> bool: ...
    
    @property
    def is_function(self) -> bool: ...
    
    @property
    def is_class(self) -> bool: ...

@dataclass
class GraphStats:
    nodes: int = 0
    edges: int = 0
    
    @property
    def average_degree(self) -> float: ...
```

## Production Checklist

Before relying on the code graph for autonomous agents or CI pipelines, verify:

* [ ] You call `index_repository()` immediately after opening the session to populate the graph from existing files.
* [ ] You call `start_watching()` after indexing in long-running daemons to catch future changes.
* [ ] You call `stop_watching()` during graceful shutdown to release filesystem notification handles.
* [ ] You use `stats()` to monitor codebase growth and coupling metrics over time.
* [ ] You feed graph `query` results into your Agent's system prompt to provide structural context.
* [ ] You use `find_definition` and `find_references` for precise navigation instead of regex-based search.
* [ ] You combine graph search with the Risk API to evaluate the blast radius before applying automated diffs.
* [ ] You handle `False` from `start_watching()` in Docker containers that lack filesystem notification support.
* [ ] You pass specific `extensions` to `index_repository()` when working with large monorepos to reduce startup time.

## What to read next

* [Search API](search.md): Dive deeper into the BM25 and vector index that powers the hybrid search.
* [Risk API](risk.md): Use the code graph to calculate blast radius and enforce approval gates.
* [LSP API](lsp.md): Combine graph traversal with Language Server Protocol for exact definition and reference mapping.
* [Session API](session.md): Understand how the session exposes the graph alongside every other infrastructure tool.
