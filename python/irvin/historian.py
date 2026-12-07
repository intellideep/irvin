"""Historian API for Git timeline and narrative analysis.

This module provides a high-level Python interface to the Irvin Historian
subsystem, which indexes Git commit history with semantic embeddings and
generates natural language narratives about code evolution. The historian
tracks which files and symbols were affected by each commit, enabling
powerful queries about the history of specific code entities.
"""
from __future__ import annotations

from typing import Any, Optional, Union

from ._json import safe_json_parse as _safe_json_parse
from .exceptions import IrvinInternalError, IrvinValidationError
from .types import HistorianEntry, HistorianQueryResult


def _parse_entries_result(
    result: Union[str, list, Any],
    context: str,
) -> list[HistorianEntry]:
    """Parse historian entries from either JSON string or list of dicts.

    The Rust FFI may return either a JSON-encoded string or a list of
    dictionaries depending on the serialization path. This helper normalizes
    both formats into a list of HistorianEntry instances.
    """
    if isinstance(result, str):
        data = _safe_json_parse(result, context=context)
        entries_data = data if isinstance(data, list) else data.get("entries", [])
    elif isinstance(result, list):
        entries_data = result
    else:
        raise IrvinInternalError(
            f"Unexpected result type from {context}: {type(result).__name__}"
        )

    return [HistorianEntry.from_dict(e) for e in entries_data]


class HistorianAPI:
    """High-level API for Git timeline and narrative analysis.

    The historian subsystem indexes the Git commit history of the workspace,
    extracting affected files and symbols from each commit message and diff.
    Each entry is embedded using the sentence embedder for semantic search
    capabilities.

    This API provides three query modes: natural language queries that
    generate narrative summaries, file-scoped history that tracks all
    commits touching a specific file, and symbol-scoped history that
    tracks commits mentioning or modifying a specific code entity.
    """

    __slots__ = ("_tools",)

    def __init__(self, engine_tools: Any) -> None:
        """Initialize HistorianAPI with engine tools reference.

        The engine_tools parameter provides access to the underlying Rust
        historian implementation through the FFI boundary.
        """
        self._tools = engine_tools

    async def query_narrative(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> HistorianQueryResult:
        """Query the historian timeline with natural language and generate a narrative.

        Performs a semantic search across all indexed commits using the query
        string, then generates a natural language narrative summarizing the
        evolution of the matching code entities over time.

        The top_k parameter controls how many commits are included in the
        narrative, defaulting to 10 when not specified. Higher values produce
        more detailed narratives but take longer to generate.

        Returns a HistorianQueryResult containing the generated narrative text
        and the list of matching HistorianEntry objects. Raises
        IrvinValidationError if the query is empty or top_k is less than 1.
        """
        if not query or not query.strip():
            raise IrvinValidationError("query cannot be empty")

        effective_top_k = top_k if top_k is not None else 10
        if effective_top_k < 1:
            raise IrvinValidationError("top_k must be at least 1")

        result_json = await self._tools.query_narrative(query, effective_top_k)
        data = _safe_json_parse(result_json, context="historian narrative")
        return HistorianQueryResult.from_dict(data)

    async def get_file_history(
        self,
        file_path: str,
        top_k: Optional[int] = None,
    ) -> list[HistorianEntry]:
        """Get the commit history for a specific file.

        Returns all indexed commits that touched the specified file, ordered
        by timestamp with the most recent commit first. This is useful for
        understanding how a file evolved over time and who made changes to it.

        The file_path parameter should be relative to the workspace root.
        The top_k parameter limits the number of commits returned, defaulting
        to 20 when not specified.

        Returns a list of HistorianEntry objects. Raises IrvinValidationError
        if file_path is empty or top_k is less than 1.
        """
        if not file_path or not file_path.strip():
            raise IrvinValidationError("file_path cannot be empty")

        effective_top_k = top_k if top_k is not None else 20
        if effective_top_k < 1:
            raise IrvinValidationError("top_k must be at least 1")

        result = await self._tools.get_file_history(file_path, effective_top_k)
        return _parse_entries_result(result, context="file history")

    async def get_symbol_history(
        self,
        symbol_name: str,
        top_k: Optional[int] = None,
    ) -> list[HistorianEntry]:
        """Get the commit history for a specific code symbol.

        Returns all indexed commits that mention or modified the specified
        symbol (function, class, variable, etc.), ordered by timestamp with
        the most recent commit first. This is useful for tracking the
        evolution of a specific code entity across the project history.

        The symbol_name parameter is matched case-insensitively against commit
        messages and extracted symbol lists. The top_k parameter limits the
        number of commits returned, defaulting to 20 when not specified.

        Returns a list of HistorianEntry objects. Raises IrvinValidationError
        if symbol_name is empty or top_k is less than 1.
        """
        if not symbol_name or not symbol_name.strip():
            raise IrvinValidationError("symbol_name cannot be empty")

        effective_top_k = top_k if top_k is not None else 20
        if effective_top_k < 1:
            raise IrvinValidationError("top_k must be at least 1")

        result = await self._tools.get_symbol_history(symbol_name, effective_top_k)
        return _parse_entries_result(result, context="symbol history")

    def indexed_commits_count(self) -> int:
        """Get the total number of indexed commits.

        Returns the count of commits that have been indexed by the historian
        subsystem. This number grows as the background indexer processes new
        commits from the Git repository.

        A count of zero indicates that either the historian has not yet
        indexed any commits or the repository has no commit history.
        """
        return self._tools.indexed_commits_count()
