"""Graph API for code navigation and dependency analysis.

This module provides a high-level Python interface to the Irvin code graph,
which represents the codebase as a directed graph of symbols, files, and
their relationships. The graph supports symbol resolution, subgraph queries,
hybrid search combining BM25 and semantic similarity, and automatic file
watching for live updates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from ._json import safe_json_dict as _safe_json_parse
from .exceptions import IrvinValidationError
from .types import CodeLocation

if TYPE_CHECKING:
    from .irvin_core import GraphTools


@dataclass
class GraphNode:
    """Represents a node in the code graph.

    Each node corresponds to a code entity such as a file, class, function,
    or import statement. Nodes contain metadata about their location in the
    source code and their signature for display purposes.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    id: str
    name: str
    entity_type: str
    file_path: str
    line_start: int = 0
    line_end: int = 0
    signature: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphNode:
        """Construct GraphNode from dictionary."""
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            entity_type=data.get("entity_type", "unknown"),
            file_path=data.get("file_path", ""),
            line_start=data.get("line_start", 0),
            line_end=data.get("line_end", 0),
            signature=data.get("signature", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "entity_type": self.entity_type,
            "file_path": self.file_path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "signature": self.signature,
        }

    @property
    def is_file(self) -> bool:
        """Check if this node represents a file."""
        return self.entity_type == "file"

    @property
    def is_function(self) -> bool:
        """Check if this node represents a function."""
        return self.entity_type == "function"

    @property
    def is_class(self) -> bool:
        """Check if this node represents a class."""
        return self.entity_type == "class"


@dataclass
class GraphStats:
    """Statistics about the code graph.

    Contains counts of nodes and edges in the graph, providing a high-level
    overview of the codebase structure and complexity.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    nodes: int = 0
    edges: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphStats:
        """Construct GraphStats from dictionary."""
        return cls(
            nodes=data.get("nodes", 0),
            edges=data.get("edges", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "nodes": self.nodes,
            "edges": self.edges,
        }

    @property
    def average_degree(self) -> float:
        """Calculate the average degree (edges per node).

        Returns 0.0 if there are no nodes.
        """
        if self.nodes == 0:
            return 0.0
        return self.edges / self.nodes


class GraphAPI:
    """High-level API for code graph navigation and analysis.

    This class wraps the underlying Rust GraphTools implementation to provide
    Pythonic access to code graph operations including symbol resolution,
    subgraph queries, hybrid search, and file watching for live updates.

    The code graph represents the codebase as a directed graph where nodes
    are code entities (files, classes, functions, imports) and edges represent
    relationships between them (contains, calls, imports, inherits).

    Code navigation operations (find_definition, find_references) use the
    HybridResolver which combines LSP, Code Graph, and semantic search
    strategies for robust symbol resolution across the entire codebase.

    Example usage demonstrates querying the graph for symbol dependencies,
    searching for code locations, and monitoring file changes.

    Use `.to_dict()` on any returned object if you need the raw dictionary form.
    """

    __slots__ = ("_graph",)

    def __init__(self, graph_tools: GraphTools) -> None:
        """Initialize GraphAPI with GraphTools reference.

        The graph_tools parameter provides access to the underlying Rust
        graph implementation through the FFI boundary.
        """
        self._graph = graph_tools

    async def find_definition(
        self,
        symbol: str,
        from_file: Optional[str] = None,
    ) -> Optional[CodeLocation]:
        """Find the definition location of a symbol via hybrid resolution.

        Uses the HybridResolver which combines LSP, Code Graph, and semantic
        search strategies. The LSP path is tried first with a timeout; on
        miss or timeout, the resolver falls back to the Code Graph.

        The from_file parameter provides context for resolving relative
        imports and module paths. When provided, its extension is used to
        select the appropriate language server.

        Returns a CodeLocation object when the definition is found, or
        None if the symbol definition cannot be located in the codebase.
        Use .to_dict() on the result if you need the raw dictionary form.

        Raises IrvinValidationError if symbol is empty.
        """
        if not symbol or not symbol.strip():
            raise IrvinValidationError("symbol cannot be empty")

        result = await self._graph.find_definition(symbol, from_file)
        if result is None:
            return None
        return CodeLocation.from_ffi(result)

    async def find_references(
        self,
        symbol: str,
        from_file: Optional[str] = None,
    ) -> list[CodeLocation]:
        """Find all references to a symbol across the codebase.

        Uses the HybridResolver which combines LSP and Code Graph queries.
        The LSP path is tried first; if it returns no references or times
        out, the resolver falls back to a Code Graph subgraph expansion
        that collects all nodes whose name contains the symbol.

        The from_file parameter provides context for resolving the symbol's
        scope and visibility. When provided, its extension selects the
        appropriate language server.

        Returns a list of CodeLocation objects. Returns an empty list if no
        references are found.
        Use .to_dict() on any result if you need the raw dictionary form.

        Raises IrvinValidationError if symbol is empty.
        """
        if not symbol or not symbol.strip():
            raise IrvinValidationError("symbol cannot be empty")

        results = await self._graph.find_references(symbol, from_file)
        if not results:
            return []
        return [CodeLocation.from_ffi(r) for r in results]

    async def query(
        self, seeds: list[str], depth: Optional[int] = None
    ) -> list[GraphNode]:
        """Query the code graph for nodes matching seed symbols.

        Performs a breadth-first search starting from the provided seed symbols
        and returns all nodes reachable within the specified depth. This is
        useful for finding dependencies, callers, and related code entities.

        The seeds parameter is a list of symbol names to use as starting points.
        The depth parameter controls how many hops to traverse from each seed,
        defaulting to 2 when not specified.

        Returns a list of GraphNode objects, each containing node metadata
        including id, name, entity_type, file_path, line_start, line_end,
        and signature. Callers that need the raw dictionary form can invoke
        .to_dict() on any result.

        Raises IrvinValidationError if seeds is empty or depth is negative.
        """
        if not seeds:
            raise IrvinValidationError("seeds cannot be empty")

        effective_depth = depth if depth is not None else 2
        if effective_depth < 0:
            raise IrvinValidationError("depth cannot be negative")

        result = await self._graph.query(seeds, effective_depth)

        if isinstance(result, list):
            nodes_raw = result
        elif isinstance(result, str):
            data = _safe_json_parse(result, context="graph query")
            nodes_raw = data.get("nodes", [])
        elif isinstance(result, dict):
            nodes_raw = result.get("nodes", [])
        else:
            nodes_raw = []

        return [GraphNode.from_dict(d) if isinstance(d, dict) else d for d in nodes_raw]

    def stats(self) -> GraphStats:
        """Get code graph statistics.

        Returns a GraphStats object containing the total number of nodes and
        edges in the code graph, along with the computed average_degree
        property. This provides a high-level overview of the codebase
        structure and complexity.
        """
        result = self._graph.stats()
        if isinstance(result, dict):
            return GraphStats.from_dict(result)
        elif isinstance(result, str):
            data = _safe_json_parse(result, context="graph stats")
            return GraphStats.from_dict(data)
        else:
            return GraphStats(nodes=0, edges=0)

    async def index_repository(self, extensions: Optional[list[str]] = None) -> int:
        """Walk the workspace recursively and index every file matching the extensions.

        Args:
            extensions: List of file extensions to index (without dots).
                When None, indexes all supported languages:
                py, js, jsx, ts, tsx, vue, java, go, rs, cpp, c.

        Returns:
            Number of files successfully indexed.
        """
        ext_list = extensions if extensions is not None else [
            "py", "js", "jsx", "ts", "tsx", "vue", "java", "go", "rs", "cpp", "c"
        ]
        result = await self._graph.index_repository(ext_list)
        if isinstance(result, int):
            return result
        elif isinstance(result, str):
            data = _safe_json_parse(result, context="index_repository")
            return data.get("indexed", 0)
        else:
            return 0

    async def search(
        self, query: str, top_k: Optional[int] = None
    ) -> list[CodeLocation]:
        """Search the codebase using hybrid search combining BM25 and semantic similarity.

        Performs a hybrid search that combines lexical matching (BM25) with
        semantic similarity using sentence embeddings. Results are ranked by
        a weighted combination of both signals.

        The query parameter is the search string. The top_k parameter limits
        the number of results returned, defaulting to 10 when not specified.

        Returns a list of CodeLocation objects, each containing file_path,
        line, column, symbol (if available), and source indicating where the
        result came from (e.g., "lsp", "graph", "search"). Callers that need
        the raw dictionary form can invoke .to_dict() on any result.

        Raises IrvinValidationError if query is empty or top_k is less than 1.
        """
        if not query or not query.strip():
            raise IrvinValidationError("query cannot be empty")

        effective_top_k = top_k if top_k is not None else 10
        if effective_top_k < 1:
            raise IrvinValidationError("top_k must be at least 1")

        results = await self._graph.search(query, effective_top_k)
        if not results:
            return []

        output: list[CodeLocation] = []
        for r in results:
            if isinstance(r, dict):
                output.append(CodeLocation.from_dict(r))
            elif isinstance(r, CodeLocation):
                output.append(r)
            else:
                output.append(
                    CodeLocation(
                        file_path=getattr(r, "file_path", ""),
                        line=getattr(r, "line", 0),
                        column=getattr(r, "column", 0),
                        symbol=getattr(r, "symbol", None),
                        source=getattr(r, "source", "unknown"),
                    )
                )
        return output

    async def start_watching(self, debounce_seconds: Optional[float] = None) -> bool:
        """Start watching the workspace for file changes to update the graph.

        Enables automatic graph updates when files are created, modified, or
        deleted in the workspace. The watcher uses debouncing to avoid excessive
        reindexing during rapid file changes.

        Args:
            debounce_seconds: Time in seconds to wait after a file change before
                triggering a reindex. Defaults to 1.5 seconds.

        Returns:
            True if watching started successfully. Returns False if the
            watcher was already running or if starting the watcher failed.

        Note:
            File watching is only available on platforms that support filesystem
            notifications (Linux, macOS, Windows). On unsupported platforms, this
            method returns False.
        """
        result = await self._graph.start_watching(debounce_seconds)
        if isinstance(result, bool):
            return result
        if isinstance(result, str):
            data = _safe_json_parse(result, context="start watching")
            return data.get("success", True)
        return True

    async def stop_watching(self) -> bool:
        """Stop watching the workspace for file changes.

        Disables the file watcher and stops automatic graph updates.

        Returns:
            True if watching stopped successfully or if it was not running.
        """
        result = await self._graph.stop_watching()
        if isinstance(result, bool):
            return result
        if isinstance(result, str):
            data = _safe_json_parse(result, context="stop watching")
            return data.get("success", True)
        return True
