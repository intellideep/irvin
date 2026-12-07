"""Search API for hybrid code search combining BM25, semantic embeddings, and graph expansion.

This module provides a high-level Python interface to the Irvin search engine,
which indexes the codebase into semantic chunks and supports hybrid retrieval
combining lexical BM25 matching with vector similarity search. Results are
expanded through the code graph to include structurally related symbols.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from .exceptions import IrvinValidationError
from .types import SearchChunk, SearchResult

if TYPE_CHECKING:
    from .irvin_core import SearchTools


def _normalize_search_result(raw: Any) -> SearchResult:
    """Convert a search result from the FFI layer into a Python SearchResult.

    The Rust FFI may return either a PyO3 SearchResultPy object with
    attributes or a plain dictionary. This helper normalizes both formats
    into the Python SearchResult dataclass for consistent downstream usage.
    """
    if isinstance(raw, SearchResult):
        return raw

    if isinstance(raw, dict):
        return SearchResult.from_dict(raw)

    chunk_raw = getattr(raw, "chunk", None)
    if chunk_raw is not None:
        if isinstance(chunk_raw, dict):
            chunk = SearchChunk.from_dict(chunk_raw)
        elif isinstance(chunk_raw, SearchChunk):
            chunk = chunk_raw
        else:
            chunk = SearchChunk(
                content=getattr(chunk_raw, "content", ""),
                file_path=getattr(chunk_raw, "file_path", ""),
                start_line=getattr(chunk_raw, "start_line", 0),
                end_line=getattr(chunk_raw, "end_line", 0),
                symbol=getattr(chunk_raw, "symbol", None),
                chunk_type=getattr(chunk_raw, "chunk_type", ""),
            )
    else:
        chunk = SearchChunk(
            content=getattr(raw, "content", ""),
            file_path=getattr(raw, "file_path", ""),
            start_line=getattr(raw, "start_line", 0),
            end_line=getattr(raw, "end_line", 0),
            symbol=getattr(raw, "symbol", None),
            chunk_type=getattr(raw, "chunk_type", ""),
        )

    return SearchResult(
        chunk=chunk,
        score=getattr(raw, "score", 0.0),
        bm25_score=getattr(raw, "bm25_score", 0.0),
        vector_score=getattr(raw, "vector_score", 0.0),
        formatted_context=getattr(raw, "formatted_context", ""),
    )


@dataclass
class IndexStats:
    """Statistics from a search index build or rebuild operation.

    Contains the number of chunks and files indexed, along with the
    total build time in milliseconds.
    """

    chunks_indexed: int = 0
    files_indexed: int = 0
    build_time_ms: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexStats:
        """Construct IndexStats from a dictionary."""
        return cls(
            chunks_indexed=data.get("chunks_indexed", 0),
            files_indexed=data.get("files_indexed", 0),
            build_time_ms=data.get("build_time_ms", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "chunks_indexed": self.chunks_indexed,
            "files_indexed": self.files_indexed,
            "build_time_ms": self.build_time_ms,
        }


class SearchAPI:
    """High-level API for hybrid code search operations.

    The search engine indexes the codebase into semantic chunks extracted
    from the code graph, computing sentence embeddings for each chunk.
    Queries combine BM25 lexical matching with vector similarity search,
    weighted by the alpha parameter. Results are expanded through the
    code graph to include structurally related symbols and dependencies.

    The search index is persisted to disk and loaded automatically when
    the engine initializes. Use rebuild_index() to force a complete
    reindex of the codebase, or index_file() to update a single file
    incrementally after edits.
    """

    __slots__ = ("_search",)

    def __init__(self, search_tools: SearchTools) -> None:
        """Initialize SearchAPI with engine tools reference.

        The search_tools parameter provides access to the underlying Rust
        search implementation through the FFI boundary.
        """
        self._search = search_tools

    async def hybrid_search(
        self,
        query: str,
        top_k: int = 10,
        alpha: float = 0.5,
        depth: int = 2,
        type_filter: Optional[str] = None,
    ) -> list[SearchResult]:
        """Perform a hybrid search combining BM25, semantic embeddings, and graph expansion.

        The query is matched against the search index using a weighted
        combination of BM25 lexical scoring and vector cosine similarity.
        The alpha parameter controls the balance between the two signals:
        0.0 produces pure BM25 results, 1.0 produces pure vector results,
        and 0.5 (the default) gives equal weight to both.

        Results are expanded through the code graph up to the specified
        depth, including structurally related symbols such as callers,
        callees, and type definitions. The type_filter parameter can
        restrict results to specific entity types like function, class,
        or module.

        Returns a list of SearchResult objects, each containing the search
        chunk metadata, combined score, individual BM25 and vector scores,
        and a formatted context string suitable for display. Callers that
        need the raw dictionary form can invoke .to_dict() on any result.

        Raises IrvinValidationError if query is empty or parameters are invalid.
        """
        if not query or not query.strip():
            raise IrvinValidationError("query cannot be empty")

        if top_k < 1:
            raise IrvinValidationError("top_k must be at least 1")

        if not 0.0 <= alpha <= 1.0:
            raise IrvinValidationError("alpha must be between 0.0 and 1.0")

        if depth < 0:
            raise IrvinValidationError("depth cannot be negative")

        results = await self._search.hybrid_search(
            query, top_k, alpha, depth, type_filter
        )
        return [_normalize_search_result(r) for r in results]

    async def index_file(self, file_path: str) -> int:
        """Index a single file and persist changes to disk.

        Extracts semantic chunks from the specified file using the code
        graph, computes embeddings for each chunk, and adds them to the
        search index. The updated index is persisted to disk immediately.

        The file_path parameter should be relative to the workspace root.
        Returns the number of chunks indexed from the file. Raises
        IrvinValidationError if file_path is empty.
        """
        if not file_path or not file_path.strip():
            raise IrvinValidationError("file_path cannot be empty")

        return await self._search.index_file(file_path)

    def indexed_chunks_count(self) -> int:
        """Get the total number of indexed chunks.

        Returns the count of semantic chunks currently stored in the
        search index. Each chunk represents a code entity or a portion
        of a file that has been embedded for similarity search.

        A count of zero indicates that the search index is empty and
        needs to be built using rebuild_index().
        """
        return self._search.indexed_chunks_count()

    def indexed_symbols_count(self) -> int:
        """Get the total number of indexed symbols.

        Returns the count of code symbols (functions, classes, modules,
        etc.) that have been indexed. This count excludes file-level
        chunks and only includes named code entities.
        """
        return self._search.indexed_symbols_count()

    async def rebuild_index(self) -> IndexStats:
        """Rebuild the entire search index from the code graph.

        Performs a full reindex of the codebase, extracting semantic
        chunks from all files tracked by the code graph, computing
        embeddings, and persisting the updated index to disk. This
        operation replaces the existing index entirely.

        Use this method after significant codebase changes or when the
        search index is empty or corrupted. For incremental updates
        after editing a single file, use index_file() instead.

        Returns an IndexStats object containing chunks_indexed,
        files_indexed, and build_time_ms statistics.
        """
        result = await self._search.rebuild_index()
        if isinstance(result, dict):
            return IndexStats.from_dict(result)
        return IndexStats(chunks_indexed=result, files_indexed=0, build_time_ms=0)
