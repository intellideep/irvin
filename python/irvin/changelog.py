"""Changelog API for automated impact documentation and change tracking.

This module provides Python access to the Irvin changelog subsystem, which
automatically documents code changes with impact analysis, risk assessment,
and narrative summaries. The changelog tracks modifications to the codebase
including files changed, symbols affected, and potential downstream impacts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ._json import safe_json_dict as _safe_parse_json
from .exceptions import IrvinInternalError, IrvinValidationError


@dataclass
class ChangelogEntry:
    """Represents a single changelog entry with impact analysis.

    Each entry documents a specific code change including the timestamp,
    command that triggered it, actor who performed it, files modified,
    risk level, and the original goal if available.

    Use `.to_dict()` if you need the raw dictionary form.
    """
    timestamp: str
    command: str
    actor: str
    files_modified: int
    risk_level: str
    goal: str
    change_id: str = ""
    link: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChangelogEntry:
        """Construct ChangelogEntry from dictionary.

        Args:
            data: Dictionary from JSON response.

        Returns:
            Populated ChangelogEntry instance.
        """
        return cls(
            timestamp=data.get("timestamp", ""),
            command=data.get("command", ""),
            actor=data.get("actor", ""),
            files_modified=data.get("files_modified", 0),
            risk_level=data.get("risk_level", "unknown"),
            goal=data.get("goal", ""),
            change_id=data.get("change_id", ""),
            link=data.get("link", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of the entry.
        """
        return {
            "timestamp": self.timestamp,
            "command": self.command,
            "actor": self.actor,
            "files_modified": self.files_modified,
            "risk_level": self.risk_level,
            "goal": self.goal,
            "change_id": self.change_id,
            "link": self.link,
        }


@dataclass
class ChangelogResult:
    """Result from a changelog query containing entries and metadata.

    Wraps a list of changelog entries along with total count and
    pagination information if available.

    Use `.to_dict()` if you need the raw dictionary form.
    """
    entries: list[ChangelogEntry] = field(default_factory=list)
    total_count: int = 0
    limit: int = 10

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChangelogResult:
        """Construct ChangelogResult from dictionary.

        Args:
            data: Dictionary from JSON response.

        Returns:
            Populated ChangelogResult instance.
        """
        entries_data = data.get("entries", [])
        entries = [ChangelogEntry.from_dict(e) for e in entries_data]

        return cls(
            entries=entries,
            total_count=data.get("total_count", len(entries)),
            limit=data.get("limit", 10),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of the result.
        """
        return {
            "entries": [e.to_dict() for e in self.entries],
            "total_count": self.total_count,
            "limit": self.limit,
        }


class ChangelogAPI:
    """High-level API for accessing automated changelog documentation.

    The changelog system automatically tracks code changes and generates
    impact analysis reports. This API provides methods to retrieve recent
    changelog entries and generate detailed narratives for specific changes.

    Each changelog entry includes information about files modified, risk
    level assessment, symbols affected, and downstream dependencies that
    may be impacted by the change.

    Use `.to_dict()` on any returned object if you need the raw dictionary form.
    """

    __slots__ = ("_tools",)

    def __init__(self, engine_tools: Any) -> None:
        """Initialize ChangelogAPI with engine tools reference.

        The engine_tools parameter provides access to the underlying Rust
        changelog implementation through the FFI boundary.
        """
        self._tools = engine_tools

    def is_enabled(self) -> bool:
        """Check if the changelog subsystem is enabled.

        Returns True when the .irvin/changes directory exists in the
        workspace, meaning changelog recording is active. Returns False
        when the directory is absent and no entries can be recorded or
        retrieved.

        Synchronous: reads the filesystem check result directly without
        crossing the async boundary.
        """
        if hasattr(self._tools, "is_enabled"):
            return bool(self._tools.is_enabled())
        return False

    async def get_entries(self, limit: Optional[int] = None) -> ChangelogResult:
        """Retrieve recent changelog entries.

        Returns a ChangelogResult containing changelog entries sorted by
        timestamp in descending order. Each entry contains information about
        the change including timestamp, command, actor, files modified, risk
        level, and goal.

        The limit parameter controls the maximum number of entries returned.
        When None, defaults to 10 entries. The actual number returned may be
        less if fewer entries exist in the changelog.

        Use `.to_dict()` on the result or any entry if you need the raw
        dictionary form.

        Raises IrvinValidationError when limit is less than 1.
        """
        if limit is not None and limit < 1:
            raise IrvinValidationError("limit must be at least 1")
        result = await self._tools.get_entries(limit)
        entries: list[Any] = []
        if isinstance(result, list):
            entries = result
        elif isinstance(result, dict):
            entries = result.get("entries", [])
        elif isinstance(result, str):
            try:
                parsed = _safe_parse_json(result, context="changelog entries")
            except IrvinInternalError:
                parsed = {}
            entries = parsed.get("entries", []) if isinstance(parsed, dict) else []
        return ChangelogResult(
            entries=[ChangelogEntry.from_dict(e) if isinstance(e, dict) else e for e in entries],
            total_count=len(entries),
            limit=limit or 10,
        )

    async def generate_narrative(self, change_id: str) -> str:
        """Generate a detailed narrative for a specific change record.

        The narrative provides a human-readable description of the change
        including what was modified, why it was changed, potential impacts
        on the codebase, and any risk factors identified during impact
        analysis.

        The change_id parameter can be either the unique change identifier
        or the directory name where the change record is stored. The narrative
        is returned as a Markdown-formatted string suitable for display in
        documentation or reports.

        Returns the complete narrative as a string. Raises IrvinValidationError
        when change_id is empty, and IrvinInternalError when the change
        record cannot be found or narrative generation fails.
        """
        if not change_id or not change_id.strip():
            raise IrvinValidationError("change_id cannot be empty")

        return await self._tools.generate_narrative(change_id)

    async def get_entry_by_id(self, change_id: str) -> Optional[ChangelogEntry]:
        """Retrieve a specific changelog entry by its ID.

        Searches through changelog entries to find one matching the provided
        change_id. Returns the entry as a ChangelogEntry object if found,
        or None if no matching entry exists.

        This is a convenience method that searches through get_entries results.
        For large changelogs, consider using generate_narrative directly with
        the change_id instead.
        """
        if not change_id or not change_id.strip():
            return None

        result = await self.get_entries(limit=100)

        for entry in result.entries:
            if entry.change_id == change_id:
                return entry

        return None
