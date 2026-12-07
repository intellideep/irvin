"""Production tests for irvin.changelog module."""
import json

import pytest
from unittest.mock import AsyncMock, Mock

from irvin._json import safe_json_dict
from irvin.changelog import (
    ChangelogAPI,
    ChangelogEntry,
    ChangelogResult,
)
from irvin.exceptions import IrvinInternalError, IrvinValidationError


class TestSafeJsonDict:
    """Tests for the safe_json_dict helper used internally by ChangelogAPI."""

    def test_parse_valid_json_string(self):
        """Valid JSON string is parsed correctly."""
        raw = '{"entries": [], "total_count": 0}'
        result = safe_json_dict(raw)

        assert result == {"entries": [], "total_count": 0}

    def test_return_dict_unchanged(self):
        """Already-parsed dict is returned as-is."""
        original = {"entries": [], "total_count": 5}
        result = safe_json_dict(original)

        assert result is original

    def test_invalid_json_raises_error(self):
        """Invalid JSON raises IrvinInternalError."""
        raw = "not valid json {"

        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict(raw, context="changelog")

        assert "Failed to parse changelog" in str(exc_info.value)
        assert "not valid json" in str(exc_info.value)

    def test_empty_string_raises_error(self):
        """Empty string raises IrvinInternalError."""
        with pytest.raises(IrvinInternalError):
            safe_json_dict("")

    def test_non_string_non_dict_wrapped(self):
        """Non-string, non-dict values are wrapped in raw key."""
        result = safe_json_dict(123)
        assert result == {"raw": 123}

        result = safe_json_dict(None)
        assert result == {"raw": None}

    def test_long_json_truncated_in_error(self):
        """Long JSON is truncated in error message."""
        long_json = "x" * 500

        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict(long_json, context="test")

        error_msg = str(exc_info.value)
        assert len(error_msg) < 400

    def test_context_included_in_error(self):
        """Context parameter is included in error message."""
        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict("invalid", context="changelog entries")

        assert "changelog entries" in str(exc_info.value)


class TestChangelogEntry:
    """Tests for ChangelogEntry dataclass."""

    def test_from_dict_basic(self):
        """ChangelogEntry can be created from basic dictionary."""
        data = {
            "timestamp": "2024-01-15T10:30:00Z",
            "command": "edit",
            "actor": "developer",
            "files_modified": 3,
            "risk_level": "low",
            "goal": "Fix bug in authentication",
        }

        entry = ChangelogEntry.from_dict(data)

        assert entry.timestamp == "2024-01-15T10:30:00Z"
        assert entry.command == "edit"
        assert entry.actor == "developer"
        assert entry.files_modified == 3
        assert entry.risk_level == "low"
        assert entry.goal == "Fix bug in authentication"
        assert entry.change_id == ""
        assert entry.link == ""

    def test_from_dict_with_all_fields(self):
        """ChangelogEntry can be created from complete dictionary."""
        data = {
            "timestamp": "2024-01-15T10:30:00Z",
            "command": "refactor",
            "actor": "lead-developer",
            "files_modified": 10,
            "risk_level": "medium",
            "goal": "Improve performance",
            "change_id": "change-abc123",
            "link": "/changes/change-abc123",
        }

        entry = ChangelogEntry.from_dict(data)

        assert entry.change_id == "change-abc123"
        assert entry.link == "/changes/change-abc123"

    def test_from_dict_with_missing_fields(self):
        """ChangelogEntry handles missing optional fields."""
        data = {
            "timestamp": "2024-01-15T10:30:00Z",
            "command": "edit",
        }

        entry = ChangelogEntry.from_dict(data)

        assert entry.timestamp == "2024-01-15T10:30:00Z"
        assert entry.command == "edit"
        assert entry.actor == ""
        assert entry.files_modified == 0
        assert entry.risk_level == "unknown"
        assert entry.goal == ""

    def test_to_dict(self):
        """ChangelogEntry can be converted to dictionary."""
        entry = ChangelogEntry(
            timestamp="2024-01-15T10:30:00Z",
            command="edit",
            actor="developer",
            files_modified=3,
            risk_level="low",
            goal="Fix bug",
            change_id="change-123",
            link="/changes/123",
        )

        data = entry.to_dict()

        assert data["timestamp"] == "2024-01-15T10:30:00Z"
        assert data["command"] == "edit"
        assert data["actor"] == "developer"
        assert data["files_modified"] == 3
        assert data["risk_level"] == "low"
        assert data["goal"] == "Fix bug"
        assert data["change_id"] == "change-123"
        assert data["link"] == "/changes/123"

    def test_round_trip_conversion(self):
        """ChangelogEntry survives dict conversion round-trip."""
        original = ChangelogEntry(
            timestamp="2024-01-15T10:30:00Z",
            command="refactor",
            actor="lead",
            files_modified=5,
            risk_level="high",
            goal="Improve architecture",
            change_id="change-xyz",
            link="/changes/xyz",
        )

        data = original.to_dict()
        restored = ChangelogEntry.from_dict(data)

        assert restored.timestamp == original.timestamp
        assert restored.command == original.command
        assert restored.actor == original.actor
        assert restored.files_modified == original.files_modified
        assert restored.risk_level == original.risk_level
        assert restored.goal == original.goal
        assert restored.change_id == original.change_id
        assert restored.link == original.link


class TestChangelogResult:
    """Tests for ChangelogResult dataclass."""

    def test_from_dict_empty(self):
        """ChangelogResult can be created from empty dictionary."""
        data = {}

        result = ChangelogResult.from_dict(data)

        assert result.entries == []
        assert result.total_count == 0
        assert result.limit == 10

    def test_from_dict_with_entries(self):
        """ChangelogResult can be created with entries."""
        data = {
            "entries": [
                {
                    "timestamp": "2024-01-15T10:30:00Z",
                    "command": "edit",
                    "actor": "dev1",
                    "files_modified": 2,
                    "risk_level": "low",
                    "goal": "Fix typo",
                },
                {
                    "timestamp": "2024-01-15T11:00:00Z",
                    "command": "refactor",
                    "actor": "dev2",
                    "files_modified": 5,
                    "risk_level": "medium",
                    "goal": "Improve performance",
                },
            ],
            "total_count": 50,
            "limit": 20,
        }

        result = ChangelogResult.from_dict(data)

        assert len(result.entries) == 2
        assert result.total_count == 50
        assert result.limit == 20
        assert result.entries[0].actor == "dev1"
        assert result.entries[1].actor == "dev2"

    def test_from_dict_with_missing_metadata(self):
        """ChangelogResult handles missing metadata fields."""
        data = {
            "entries": [
                {
                    "timestamp": "2024-01-15T10:30:00Z",
                    "command": "edit",
                    "actor": "dev",
                    "files_modified": 1,
                    "risk_level": "low",
                    "goal": "Quick fix",
                }
            ]
        }

        result = ChangelogResult.from_dict(data)

        assert len(result.entries) == 1
        assert result.total_count == 1  # Defaults to len(entries)
        assert result.limit == 10  # Default value

    def test_to_dict(self):
        """ChangelogResult can be converted to dictionary."""
        entries = [
            ChangelogEntry(
                timestamp="2024-01-15T10:30:00Z",
                command="edit",
                actor="dev",
                files_modified=1,
                risk_level="low",
                goal="Test",
            )
        ]

        result = ChangelogResult(
            entries=entries,
            total_count=100,
            limit=10,
        )

        data = result.to_dict()

        assert len(data["entries"]) == 1
        assert data["total_count"] == 100
        assert data["limit"] == 10
        assert data["entries"][0]["actor"] == "dev"

    def test_round_trip_conversion(self):
        """ChangelogResult survives dict conversion round-trip."""
        original = ChangelogResult(
            entries=[
                ChangelogEntry(
                    timestamp="2024-01-15T10:30:00Z",
                    command="edit",
                    actor="dev",
                    files_modified=1,
                    risk_level="low",
                    goal="Test",
                    change_id="change-1",
                )
            ],
            total_count=50,
            limit=10,
        )

        data = original.to_dict()
        restored = ChangelogResult.from_dict(data)

        assert len(restored.entries) == len(original.entries)
        assert restored.total_count == original.total_count
        assert restored.limit == original.limit
        assert restored.entries[0].change_id == original.entries[0].change_id


class TestChangelogAPI:
    """Tests for ChangelogAPI class."""

    @pytest.fixture
    def mock_tools(self):
        """Create mock engine tools."""
        tools = Mock()
        tools.is_enabled = Mock(return_value=True)
        tools.get_entries = AsyncMock()
        tools.generate_narrative = AsyncMock()
        return tools

    def test_init_stores_tools_reference(self, mock_tools):
        """ChangelogAPI stores reference to engine tools."""
        api = ChangelogAPI(mock_tools)

        assert api._tools is mock_tools

    def test_is_enabled_returns_true(self, mock_tools):
        """is_enabled returns True when changelog is active."""
        mock_tools.is_enabled.return_value = True
        api = ChangelogAPI(mock_tools)

        assert api.is_enabled() is True
        mock_tools.is_enabled.assert_called_once()

    def test_is_enabled_returns_false(self, mock_tools):
        """is_enabled returns False when changelog directory is absent."""
        mock_tools.is_enabled.return_value = False
        api = ChangelogAPI(mock_tools)

        assert api.is_enabled() is False

    def test_is_enabled_no_method_returns_false(self, mock_tools):
        """is_enabled returns False when the method is not present on tools."""
        del mock_tools.is_enabled
        api = ChangelogAPI(mock_tools)

        assert api.is_enabled() is False

    @pytest.mark.asyncio
    async def test_get_entries_with_default_limit(self, mock_tools):
        """get_entries uses default limit when None provided."""
        mock_tools.get_entries.return_value = json.dumps({
            "entries": [],
            "total_count": 0,
            "limit": 10,
        })

        api = ChangelogAPI(mock_tools)
        result = await api.get_entries()

        mock_tools.get_entries.assert_called_once_with(None)
        assert isinstance(result, ChangelogResult)
        assert result.entries == []
        assert result.total_count == 0
        assert result.limit == 10

    @pytest.mark.asyncio
    async def test_get_entries_with_custom_limit(self, mock_tools):
        """get_entries passes custom limit to tools."""
        mock_tools.get_entries.return_value = json.dumps({
            "entries": [
                {
                    "timestamp": "2024-01-15T10:30:00Z",
                    "command": "edit",
                    "actor": "dev",
                    "files_modified": 1,
                    "risk_level": "low",
                    "goal": "Test",
                }
            ],
            "total_count": 100,
            "limit": 20,
        })

        api = ChangelogAPI(mock_tools)
        result = await api.get_entries(limit=20)

        mock_tools.get_entries.assert_called_once_with(20)
        assert isinstance(result, ChangelogResult)
        assert len(result.entries) == 1
        assert result.limit == 20

    @pytest.mark.asyncio
    async def test_get_entries_rejects_zero_limit(self, mock_tools):
        """get_entries raises error when limit is less than 1."""
        api = ChangelogAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="limit must be at least 1"):
            await api.get_entries(limit=0)

        mock_tools.get_entries.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_entries_rejects_negative_limit(self, mock_tools):
        """get_entries raises error when limit is negative."""
        api = ChangelogAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="limit must be at least 1"):
            await api.get_entries(limit=-5)

        mock_tools.get_entries.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_entries_handles_invalid_json(self, mock_tools):
        """get_entries handles invalid JSON gracefully with empty entries."""
        mock_tools.get_entries.return_value = "invalid json {"

        api = ChangelogAPI(mock_tools)
        result = await api.get_entries()

        # Invalid JSON is handled internally, entries list is empty
        assert isinstance(result, ChangelogResult)
        assert result.entries == []

    @pytest.mark.asyncio
    async def test_get_entries_handles_dict_response(self, mock_tools):
        """get_entries handles dict response without parsing."""
        mock_tools.get_entries.return_value = {
            "entries": [],
            "total_count": 0,
        }

        api = ChangelogAPI(mock_tools)
        result = await api.get_entries()

        assert isinstance(result, ChangelogResult)
        assert result.entries == []
        assert result.limit == 10

    @pytest.mark.asyncio
    async def test_get_entries_handles_list_response(self, mock_tools):
        """get_entries handles raw list response from tools."""
        mock_tools.get_entries.return_value = [
            {
                "timestamp": "2024-01-15T10:30:00Z",
                "command": "edit",
                "actor": "dev",
                "files_modified": 1,
                "risk_level": "low",
                "goal": "Test",
            }
        ]

        api = ChangelogAPI(mock_tools)
        result = await api.get_entries()

        assert isinstance(result, ChangelogResult)
        assert len(result.entries) == 1
        assert result.entries[0].actor == "dev"

    @pytest.mark.asyncio
    async def test_get_entries_returns_changelog_result(self, mock_tools):
        """get_entries returns ChangelogResult instance with typed entries."""
        mock_tools.get_entries.return_value = json.dumps({
            "entries": [
                {
                    "timestamp": "2024-01-15T10:30:00Z",
                    "command": "edit",
                    "actor": "dev",
                    "files_modified": 1,
                    "risk_level": "low",
                    "goal": "Test",
                }
            ],
            "total_count": 50,
            "limit": 10,
        })

        api = ChangelogAPI(mock_tools)
        result = await api.get_entries()

        assert isinstance(result, ChangelogResult)
        assert len(result.entries) == 1
        assert isinstance(result.entries[0], ChangelogEntry)
        assert result.total_count == 1  # get_entries uses len(entries)

    @pytest.mark.asyncio
    async def test_generate_narrative_success(self, mock_tools):
        """generate_narrative returns narrative string."""
        narrative = "# Change Summary\n\nFixed authentication bug..."
        mock_tools.generate_narrative.return_value = narrative

        api = ChangelogAPI(mock_tools)
        result = await api.generate_narrative("change-123")

        mock_tools.generate_narrative.assert_called_once_with("change-123")
        assert result == narrative

    @pytest.mark.asyncio
    async def test_generate_narrative_with_directory_name(self, mock_tools):
        """generate_narrative accepts directory name as change_id."""
        mock_tools.generate_narrative.return_value = "Narrative content"

        api = ChangelogAPI(mock_tools)
        result = await api.generate_narrative("2024-01-15_fix-auth-bug")

        mock_tools.generate_narrative.assert_called_once_with("2024-01-15_fix-auth-bug")
        assert result == "Narrative content"

    @pytest.mark.asyncio
    async def test_generate_narrative_rejects_empty_change_id(self, mock_tools):
        """generate_narrative raises error on empty change_id."""
        api = ChangelogAPI(mock_tools)

        with pytest.raises(IrvinValidationError) as exc_info:
            await api.generate_narrative("")

        assert "change_id cannot be empty" in str(exc_info.value)
        mock_tools.generate_narrative.assert_not_called()

    @pytest.mark.asyncio
    async def test_generate_narrative_rejects_whitespace_change_id(self, mock_tools):
        """generate_narrative raises error on whitespace-only change_id."""
        api = ChangelogAPI(mock_tools)

        with pytest.raises(IrvinValidationError) as exc_info:
            await api.generate_narrative("   ")

        assert "change_id cannot be empty" in str(exc_info.value)
        mock_tools.generate_narrative.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_entry_by_id_found(self, mock_tools):
        """get_entry_by_id returns entry when found."""
        mock_tools.get_entries.return_value = json.dumps({
            "entries": [
                {
                    "timestamp": "2024-01-15T10:30:00Z",
                    "command": "edit",
                    "actor": "dev",
                    "files_modified": 1,
                    "risk_level": "low",
                    "goal": "Test",
                    "change_id": "change-123",
                },
                {
                    "timestamp": "2024-01-15T11:00:00Z",
                    "command": "refactor",
                    "actor": "lead",
                    "files_modified": 5,
                    "risk_level": "medium",
                    "goal": "Improve",
                    "change_id": "change-456",
                },
            ],
            "total_count": 100,
            "limit": 100,
        })

        api = ChangelogAPI(mock_tools)
        entry = await api.get_entry_by_id("change-456")

        assert entry is not None
        assert entry.change_id == "change-456"
        assert entry.actor == "lead"
        assert entry.command == "refactor"

    @pytest.mark.asyncio
    async def test_get_entry_by_id_not_found(self, mock_tools):
        """get_entry_by_id returns None when entry not found."""
        mock_tools.get_entries.return_value = json.dumps({
            "entries": [
                {
                    "timestamp": "2024-01-15T10:30:00Z",
                    "command": "edit",
                    "actor": "dev",
                    "files_modified": 1,
                    "risk_level": "low",
                    "goal": "Test",
                    "change_id": "change-123",
                }
            ],
            "total_count": 1,
            "limit": 100,
        })

        api = ChangelogAPI(mock_tools)
        entry = await api.get_entry_by_id("change-999")

        assert entry is None

    @pytest.mark.asyncio
    async def test_get_entry_by_id_empty_change_id(self, mock_tools):
        """get_entry_by_id returns None for empty change_id."""
        api = ChangelogAPI(mock_tools)

        entry = await api.get_entry_by_id("")
        assert entry is None
        mock_tools.get_entries.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_entry_by_id_whitespace_change_id(self, mock_tools):
        """get_entry_by_id returns None for whitespace change_id."""
        api = ChangelogAPI(mock_tools)

        entry = await api.get_entry_by_id("   ")
        assert entry is None
        mock_tools.get_entries.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_entry_by_id_searches_up_to_100_entries(self, mock_tools):
        """get_entry_by_id searches through up to 100 entries."""
        entries = [
            {
                "timestamp": f"2024-01-15T{10+i:02d}:00:00Z",
                "command": "edit",
                "actor": f"dev{i}",
                "files_modified": 1,
                "risk_level": "low",
                "goal": f"Task {i}",
                "change_id": f"change-{i}",
            }
            for i in range(50)
        ]

        mock_tools.get_entries.return_value = json.dumps({
            "entries": entries,
            "total_count": 50,
            "limit": 100,
        })

        api = ChangelogAPI(mock_tools)
        entry = await api.get_entry_by_id("change-25")

        assert entry is not None
        assert entry.change_id == "change-25"
        assert entry.actor == "dev25"
        mock_tools.get_entries.assert_called_once_with(100)


class TestChangelogAPIIntegration:
    """Integration tests for ChangelogAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_full_workflow(self):
        """Test complete workflow: check enabled, get entries then generate narrative."""
        mock_tools = Mock()
        mock_tools.is_enabled = Mock(return_value=True)

        mock_tools.get_entries = AsyncMock(return_value=json.dumps({
            "entries": [
                {
                    "timestamp": "2024-01-15T10:30:00Z",
                    "command": "refactor",
                    "actor": "lead-developer",
                    "files_modified": 8,
                    "risk_level": "medium",
                    "goal": "Improve authentication module performance",
                    "change_id": "change-auth-refactor",
                }
            ],
            "total_count": 1,
            "limit": 10,
        }))

        mock_tools.generate_narrative = AsyncMock(return_value="""# Refactor: Authentication Module

## Summary
Improved authentication module performance by optimizing database queries.

## Impact
- 8 files modified
- Medium risk level
- No breaking changes

## Details
...""")

        api = ChangelogAPI(mock_tools)

        # Verify changelog is enabled
        assert api.is_enabled() is True

        # Get recent entries
        result = await api.get_entries()
        assert isinstance(result, ChangelogResult)
        assert len(result.entries) == 1

        # Generate narrative for the entry
        entry = result.entries[0]
        narrative = await api.generate_narrative(entry.change_id)

        assert "Authentication Module" in narrative
        assert "8 files modified" in narrative
        mock_tools.generate_narrative.assert_called_once_with("change-auth-refactor")

    @pytest.mark.asyncio
    async def test_get_entry_by_id_and_generate_narrative(self):
        """Test workflow: find entry by id then generate its narrative."""
        mock_tools = Mock()
        mock_tools.get_entries = AsyncMock(return_value=json.dumps({
            "entries": [
                {
                    "timestamp": "2024-01-15T10:30:00Z",
                    "command": "fix",
                    "actor": "dev",
                    "files_modified": 2,
                    "risk_level": "low",
                    "goal": "Fix memory leak",
                    "change_id": "change-mem-leak",
                },
                {
                    "timestamp": "2024-01-15T11:00:00Z",
                    "command": "refactor",
                    "actor": "lead",
                    "files_modified": 5,
                    "risk_level": "high",
                    "goal": "Refactor database layer",
                    "change_id": "change-db-refactor",
                },
            ],
            "total_count": 2,
            "limit": 100,
        }))
        mock_tools.generate_narrative = AsyncMock(
            return_value="# Database Refactor\n\nComplete overhaul of the DB layer."
        )

        api = ChangelogAPI(mock_tools)

        # Find specific entry
        entry = await api.get_entry_by_id("change-db-refactor")
        assert entry is not None
        assert entry.risk_level == "high"

        # Generate narrative for that entry
        narrative = await api.generate_narrative(entry.change_id)
        assert "Database Refactor" in narrative

    @pytest.mark.asyncio
    async def test_disabled_changelog_still_allows_queries(self):
        """Test that queries work even when is_enabled returns False."""
        mock_tools = Mock()
        mock_tools.is_enabled = Mock(return_value=False)
        mock_tools.get_entries = AsyncMock(return_value=json.dumps({
            "entries": [],
            "total_count": 0,
            "limit": 10,
        }))

        api = ChangelogAPI(mock_tools)

        assert api.is_enabled() is False

        # Queries still work, just return empty
        result = await api.get_entries()
        assert isinstance(result, ChangelogResult)
        assert result.entries == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
