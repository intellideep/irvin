"""Memory API for long-term semantic indexing and retrieval.

This module provides a high-level Python interface to the Irvin memory
subsystem, which stores user preferences, past corrections, and learned
patterns as semantically-searchable entries. Each memory entry has a
priority level that controls the similarity threshold for retrieval,
and can be scoped to specific files, symbols, or agents.

The memory indexer uses sentence embeddings for semantic similarity
search and supports automatic relevance scoring based on recency,
access frequency, and file/symbol scope matching.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from ._json import safe_json_parse as _safe_json_parse
from .exceptions import IrvinInternalError, IrvinValidationError
from .types import MemoryEntry

if TYPE_CHECKING:
    from .irvin_core import MemoryTools


@dataclass
class MemoryStats:
    """Statistics about the memory subsystem.

    Contains aggregate counts of active and inactive memory entries,
    total access counts across all entries, and breakdowns by kind
    and priority level.
    """

    memory_count: int = 0
    memory_inactive: int = 0
    total_accesses: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryStats:
        """Construct MemoryStats from dictionary.

        Args:
            data: Dictionary from the stats() response.

        Returns:
            Populated MemoryStats instance with safe defaults
            for any missing fields.
        """
        return cls(
            memory_count=data.get("memory_count", 0),
            memory_inactive=data.get("memory_inactive", 0),
            total_accesses=data.get("total_accesses", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "memory_count": self.memory_count,
            "memory_inactive": self.memory_inactive,
            "total_accesses": self.total_accesses,
        }

    @property
    def total_entries(self) -> int:
        """Total number of entries (active + inactive)."""
        return self.memory_count + self.memory_inactive

    @property
    def active_ratio(self) -> float:
        """Ratio of active entries to total entries.

        Returns 0.0 if there are no entries.
        """
        total = self.total_entries
        if total == 0:
            return 0.0
        return self.memory_count / total


def _parse_memory_entries(raw: list[Any]) -> list[dict[str, Any]]:
    """Normalize a list of memory entries from the FFI layer.

    Each item in the list may be either a JSON-encoded string or an
    already-parsed dictionary. This helper normalizes all items to
    dictionaries for consistent downstream processing.
    """
    results: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            parsed = _safe_json_parse(item, context="memory entry")
            if isinstance(parsed, dict):
                results.append(parsed)
            else:
                results.append({"raw": parsed})
        elif isinstance(item, dict):
            results.append(item)
        else:
            results.append({"raw": item})
    return results


class MemoryAPI:
    """High-level API for long-term memory indexing and retrieval.

    The memory subsystem stores user preferences, past corrections,
    learned patterns, and explicit notes as semantically-searchable
    entries. Each entry has a priority level that determines the
    similarity threshold for retrieval: critical entries are always
    returned, while low-priority entries require high semantic
    similarity to match.

    Memory entries can be scoped to specific files or symbols, enabling
    contextual recall where memories are filtered by the current code
    location. The indexer uses sentence embeddings for semantic
    similarity and tracks access patterns for relevance scoring.

    Use `.to_dict()` on any returned object if you need the raw
    dictionary form.
    """

    __slots__ = ("_memory",)

    def __init__(self, memory_tools: MemoryTools) -> None:
        """Initialize MemoryAPI with engine tools reference.

        The memory_tools parameter provides access to the underlying
        Rust memory implementation through the FFI boundary.
        """
        self._memory = memory_tools

    async def index(
        self,
        content: str,
        priority: str = "normal",
        tags: Optional[list[str]] = None,
        explanation: Optional[str] = None,
    ) -> bool:
        """Index a memory entry for future semantic retrieval.

        Stores the content with the specified priority level and
        optional tags for categorization. The explanation parameter
        provides context about why this memory was created, which is
        displayed in the memory ledger during retrieval.

        The priority parameter controls the similarity threshold for
        retrieval. Critical entries bypass the threshold and are always
        included in results. High-priority entries require moderate
        similarity, while low-priority entries require very high
        similarity to match.

        Valid priority values are: critical, high, normal, low. Invalid
        values are rejected with IrvinValidationError before reaching
        the Rust layer.

        Returns True if the entry was successfully indexed. Raises
        IrvinValidationError if content is empty or priority is invalid.
        """
        if not content or not content.strip():
            raise IrvinValidationError("content cannot be empty")

        normalized_priority = priority.strip().lower()
        valid_priorities = ("critical", "high", "normal", "low")
        if normalized_priority not in valid_priorities:
            raise IrvinValidationError(
                f"Invalid priority '{priority}'. "
                f"Must be one of: {', '.join(valid_priorities)}"
            )

        effective_tags = list(tags) if tags else []

        return await self._memory.index(
            content, normalized_priority, effective_tags, explanation
        )

    async def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        file_path: Optional[str] = None,
    ) -> list[MemoryEntry]:
        """Search memory entries by semantic similarity to the query.

        Performs a vector similarity search using sentence embeddings,
        returning entries ranked by relevance. The relevance score
        combines semantic similarity with recency, access frequency,
        and priority-based threshold adjustments.

        The top_k parameter limits the number of results returned,
        defaulting to 10 when not specified. When file_path is provided,
        results are filtered to entries scoped to that file or global
        entries that match the query.

        Returns a list of MemoryEntry objects. Use .to_dict() on any
        result if you need the raw dictionary form.

        Raises IrvinValidationError if query is empty or top_k < 1.
        """
        if not query or not query.strip():
            raise IrvinValidationError("query cannot be empty")

        effective_top_k = top_k if top_k is not None else 10
        if effective_top_k < 1:
            raise IrvinValidationError("top_k must be at least 1")

        raw = await self._memory.search(query, effective_top_k, file_path)
        if not isinstance(raw, list):
            raise IrvinInternalError(
                f"Expected list from memory search, got {type(raw).__name__}"
            )

        data_list = _parse_memory_entries(raw)
        return [MemoryEntry.from_dict(d) for d in data_list]

    def stats(self) -> MemoryStats:
        """Get memory subsystem statistics.

        Returns a MemoryStats object containing memory_count for the
        total number of active entries, memory_inactive for deactivated
        entries, and total_accesses for the cumulative access count
        across all entries. Use .to_dict() if you need the raw form.
        """
        raw = self._memory.stats()
        if isinstance(raw, dict):
            return MemoryStats.from_dict(raw)
        elif isinstance(raw, str):
            data = _safe_json_parse(raw, context="memory stats")
            return MemoryStats.from_dict(data)
        else:
            return MemoryStats()

    async def clear_all(self) -> bool:
        """Remove all memory entries from the indexer.

        This operation is irreversible and removes all stored memories
        including user preferences, past corrections, and learned
        patterns. Use with caution.

        Returns True if all entries were successfully removed.
        """
        return await self._memory.clear_all()

    def is_available(self) -> bool:
        """Check if the memory subsystem is initialized and available.

        Returns True if the memory indexer has been initialized and can
        accept queries. Returns False if the memory subsystem is
        disabled or failed to initialize.
        """
        if hasattr(self._memory, "is_available"):
            return bool(self._memory.is_available())
        return True
