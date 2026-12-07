"""Tests for irvin.memory module."""
import pytest
from unittest.mock import AsyncMock, Mock

from irvin.memory import (
    MemoryAPI,
    MemoryStats,
    _parse_memory_entries,
)
from irvin.exceptions import IrvinInternalError, IrvinValidationError
from irvin.types import MemoryEntry, MemoryPriority


class TestParseMemoryEntries:
    """Tests for _parse_memory_entries helper function."""

    def test_parse_list_of_dicts(self):
        """List of dicts is returned unchanged."""
        raw = [
            {"id": "mem_1", "content": "test 1"},
            {"id": "mem_2", "content": "test 2"},
        ]

        result = _parse_memory_entries(raw)

        assert len(result) == 2
        assert result[0]["id"] == "mem_1"
        assert result[1]["id"] == "mem_2"

    def test_parse_list_of_json_strings(self):
        """List of JSON strings is parsed correctly."""
        import json

        raw = [
            json.dumps({"id": "mem_1", "content": "test 1"}),
            json.dumps({"id": "mem_2", "content": "test 2"}),
        ]

        result = _parse_memory_entries(raw)

        assert len(result) == 2
        assert result[0]["id"] == "mem_1"
        assert result[1]["id"] == "mem_2"

    def test_parse_mixed_list(self):
        """Mixed list of dicts and JSON strings is normalized."""
        import json

        raw = [
            {"id": "mem_1", "content": "test 1"},
            json.dumps({"id": "mem_2", "content": "test 2"}),
        ]

        result = _parse_memory_entries(raw)

        assert len(result) == 2
        assert result[0]["id"] == "mem_1"
        assert result[1]["id"] == "mem_2"

    def test_parse_empty_list(self):
        """Empty list returns empty list."""
        result = _parse_memory_entries([])

        assert result == []

    def test_parse_invalid_json_string_raises_error(self):
        """Invalid JSON string in list raises IrvinInternalError."""
        raw = ["not valid json {"]

        with pytest.raises(IrvinInternalError, match="Failed to parse memory entry"):
            _parse_memory_entries(raw)

    def test_parse_non_dict_json_wrapped(self):
        """Non-dict JSON values are wrapped in raw key."""
        import json

        raw = [json.dumps("just a string")]

        result = _parse_memory_entries(raw)

        assert len(result) == 1
        assert result[0] == {"raw": "just a string"}

    def test_parse_non_string_non_dict_wrapped(self):
        """Non-string, non-dict items are wrapped in raw key."""
        raw = [123, None, True]

        result = _parse_memory_entries(raw)

        assert len(result) == 3
        assert result[0] == {"raw": 123}
        assert result[1] == {"raw": None}
        assert result[2] == {"raw": True}


class TestMemoryStats:
    """Tests for MemoryStats dataclass."""

    def test_default_values(self):
        """MemoryStats has safe default values."""
        stats = MemoryStats()

        assert stats.memory_count == 0
        assert stats.memory_inactive == 0
        assert stats.total_accesses == 0

    def test_custom_values(self):
        """MemoryStats accepts custom values."""
        stats = MemoryStats(
            memory_count=100,
            memory_inactive=20,
            total_accesses=500,
        )

        assert stats.memory_count == 100
        assert stats.memory_inactive == 20
        assert stats.total_accesses == 500

    def test_from_dict_complete(self):
        """from_dict parses all fields correctly."""
        data = {
            "memory_count": 50,
            "memory_inactive": 10,
            "total_accesses": 200,
        }

        stats = MemoryStats.from_dict(data)

        assert stats.memory_count == 50
        assert stats.memory_inactive == 10
        assert stats.total_accesses == 200

    def test_from_dict_missing_fields(self):
        """from_dict handles missing fields with defaults."""
        data = {"memory_count": 30}

        stats = MemoryStats.from_dict(data)

        assert stats.memory_count == 30
        assert stats.memory_inactive == 0
        assert stats.total_accesses == 0

    def test_from_dict_empty(self):
        """from_dict handles empty dict with all defaults."""
        stats = MemoryStats.from_dict({})

        assert stats.memory_count == 0
        assert stats.memory_inactive == 0
        assert stats.total_accesses == 0

    def test_to_dict_round_trip(self):
        """MemoryStats survives a to_dict/from_dict round trip."""
        original = MemoryStats(
            memory_count=75,
            memory_inactive=15,
            total_accesses=300,
        )

        data = original.to_dict()
        restored = MemoryStats.from_dict(data)

        assert restored.memory_count == original.memory_count
        assert restored.memory_inactive == original.memory_inactive
        assert restored.total_accesses == original.total_accesses

    def test_total_entries_property(self):
        """total_entries returns sum of active and inactive."""
        stats = MemoryStats(memory_count=80, memory_inactive=20)

        assert stats.total_entries == 100

    def test_total_entries_zero(self):
        """total_entries returns 0 when both counts are 0."""
        stats = MemoryStats()

        assert stats.total_entries == 0

    def test_active_ratio_with_entries(self):
        """active_ratio calculates correctly with entries."""
        stats = MemoryStats(memory_count=75, memory_inactive=25)

        assert stats.active_ratio == 0.75

    def test_active_ratio_all_active(self):
        """active_ratio returns 1.0 when all entries are active."""
        stats = MemoryStats(memory_count=100, memory_inactive=0)

        assert stats.active_ratio == 1.0

    def test_active_ratio_no_entries(self):
        """active_ratio returns 0.0 when there are no entries."""
        stats = MemoryStats()

        assert stats.active_ratio == 0.0


class TestMemoryAPI:
    """Tests for MemoryAPI class."""

    @pytest.fixture
    def mock_tools(self):
        """Create mock MemoryTools.
        index, search y clear_all son async.
        stats e is_available son sync.
        """
        tools = Mock()
        tools.index = AsyncMock()
        tools.search = AsyncMock()
        tools.stats = Mock()
        tools.clear_all = AsyncMock()
        tools.is_available = Mock()
        return tools

    def test_init_stores_tools_reference(self, mock_tools):
        """MemoryAPI stores reference to MemoryTools."""
        api = MemoryAPI(mock_tools)

        assert api._memory is mock_tools

    @pytest.mark.asyncio
    async def test_index_basic(self, mock_tools):
        """index calls tools with normalized parameters."""
        mock_tools.index.return_value = True

        api = MemoryAPI(mock_tools)
        result = await api.index("User prefers functional style", "high")

        assert result is True
        mock_tools.index.assert_called_once_with(
            "User prefers functional style", "high", [], None
        )

    @pytest.mark.asyncio
    async def test_index_with_all_params(self, mock_tools):
        """index passes all parameters to tools."""
        mock_tools.index.return_value = True

        api = MemoryAPI(mock_tools)
        result = await api.index(
            content="Always use ? operator instead of unwrap",
            priority="critical",
            tags=["rust", "error-handling"],
            explanation="User correction from previous session",
        )

        assert result is True
        mock_tools.index.assert_called_once_with(
            "Always use ? operator instead of unwrap",
            "critical",
            ["rust", "error-handling"],
            "User correction from previous session",
        )

    @pytest.mark.asyncio
    async def test_index_normalizes_priority_case(self, mock_tools):
        """index normalizes priority to lowercase."""
        mock_tools.index.return_value = True

        api = MemoryAPI(mock_tools)
        await api.index("test content", "HIGH")

        call_args = mock_tools.index.call_args
        assert call_args[0][1] == "high"

    @pytest.mark.asyncio
    async def test_index_normalizes_priority_whitespace(self, mock_tools):
        """index strips whitespace from priority."""
        mock_tools.index.return_value = True

        api = MemoryAPI(mock_tools)
        await api.index("test content", "  normal  ")

        call_args = mock_tools.index.call_args
        assert call_args[0][1] == "normal"

    @pytest.mark.asyncio
    async def test_index_empty_content_raises_error(self, mock_tools):
        """index raises error on empty content."""
        api = MemoryAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="content cannot be empty"):
            await api.index("", "normal")

        mock_tools.index.assert_not_called()

    @pytest.mark.asyncio
    async def test_index_whitespace_content_raises_error(self, mock_tools):
        """index raises error on whitespace-only content."""
        api = MemoryAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="content cannot be empty"):
            await api.index("   ", "normal")

        mock_tools.index.assert_not_called()

    @pytest.mark.asyncio
    async def test_index_invalid_priority_raises_error(self, mock_tools):
        """index raises error on invalid priority."""
        api = MemoryAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="Invalid priority"):
            await api.index("test content", "invalid")

        mock_tools.index.assert_not_called()

    @pytest.mark.asyncio
    async def test_index_all_valid_priorities(self, mock_tools):
        """index accepts all valid priority values."""
        mock_tools.index.return_value = True

        api = MemoryAPI(mock_tools)

        for priority in ["critical", "high", "normal", "low"]:
            result = await api.index(f"test {priority}", priority)
            assert result is True

    @pytest.mark.asyncio
    async def test_index_none_tags_becomes_empty_list(self, mock_tools):
        """index converts None tags to empty list."""
        mock_tools.index.return_value = True

        api = MemoryAPI(mock_tools)
        await api.index("test content", "normal", tags=None)

        call_args = mock_tools.index.call_args
        assert call_args[0][2] == []

    @pytest.mark.asyncio
    async def test_index_copies_tags_list(self, mock_tools):
        """index creates a copy of the tags list."""
        mock_tools.index.return_value = True

        api = MemoryAPI(mock_tools)
        original_tags = ["tag1", "tag2"]
        await api.index("test content", "normal", tags=original_tags)

        call_args = mock_tools.index.call_args
        passed_tags = call_args[0][2]
        passed_tags.append("tag3")

        assert "tag3" not in original_tags

    @pytest.mark.asyncio
    async def test_search_basic(self, mock_tools):
        """search returns typed MemoryEntry instances."""
        mock_tools.search.return_value = [
            {"id": "mem_1", "content": "test 1", "priority": "high"},
            {"id": "mem_2", "content": "test 2", "priority": "normal"},
        ]
        api = MemoryAPI(mock_tools)
        results = await api.search("authentication pattern")
        assert len(results) == 2
        assert results[0].id == "mem_1"
        assert results[1].id == "mem_2"
        mock_tools.search.assert_called_once_with("authentication pattern", 10, None)

    @pytest.mark.asyncio
    async def test_search_with_custom_top_k(self, mock_tools):
        """search respects custom top_k parameter."""
        mock_tools.search.return_value = []

        api = MemoryAPI(mock_tools)
        await api.search("test query", top_k=25)

        mock_tools.search.assert_called_once_with("test query", 25, None)

    @pytest.mark.asyncio
    async def test_search_with_file_path(self, mock_tools):
        """search passes file_path filter to tools."""
        mock_tools.search.return_value = []

        api = MemoryAPI(mock_tools)
        await api.search("test query", file_path="src/auth.rs")

        mock_tools.search.assert_called_once_with("test query", 10, "src/auth.rs")

    @pytest.mark.asyncio
    async def test_search_empty_query_raises_error(self, mock_tools):
        """search raises error on empty query."""
        api = MemoryAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.search("")

        mock_tools.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_whitespace_query_raises_error(self, mock_tools):
        """search raises error on whitespace-only query."""
        api = MemoryAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.search("   ")

        mock_tools.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_zero_top_k_raises_error(self, mock_tools):
        """search raises error on top_k < 1."""
        api = MemoryAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.search("test query", top_k=0)

        mock_tools.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_negative_top_k_raises_error(self, mock_tools):
        """search raises error on negative top_k."""
        api = MemoryAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.search("test query", top_k=-5)

        mock_tools.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_handles_json_string_results(self, mock_tools):
        """search parses JSON string results into MemoryEntry instances."""
        import json
        mock_tools.search.return_value = [
            json.dumps({"id": "mem_1", "content": "test", "priority": "normal"}),
            json.dumps({"id": "mem_2", "content": "test 2", "priority": "high"}),
        ]
        api = MemoryAPI(mock_tools)
        results = await api.search("test")
        assert len(results) == 2
        assert results[0].id == "mem_1"
        assert results[1].id == "mem_2"

    @pytest.mark.asyncio
    async def test_search_non_list_response_raises_error(self, mock_tools):
        """search raises error when tools returns non-list."""
        mock_tools.search.return_value = {"unexpected": "dict"}

        api = MemoryAPI(mock_tools)

        with pytest.raises(IrvinInternalError, match="Expected list"):
            await api.search("test query")

    @pytest.mark.asyncio
    async def test_search_returns_memory_entries(self, mock_tools):
        """search returns list of MemoryEntry instances."""
        mock_tools.search.return_value = [
            {
                "id": "mem_1",
                "content": "Always use Result type",
                "priority": "high",
                "tags": ["rust"],
                "created_at": 1700000000,
            },
            {
                "id": "mem_2",
                "content": "Prefer async/await over callbacks",
                "priority": "normal",
                "tags": ["javascript"],
                "created_at": 1700000100,
            },
        ]
        api = MemoryAPI(mock_tools)
        results = await api.search("error handling")
        assert len(results) == 2
        assert all(isinstance(r, MemoryEntry) for r in results)
        assert results[0].id == "mem_1"
        assert results[0].content == "Always use Result type"
        assert results[1].id == "mem_2"


    def test_stats_returns_memory_stats_instance(self, mock_tools):
        """stats returns a MemoryStats instance directly (sync)."""
        mock_tools.stats.return_value = {
            "memory_count": 150,
            "memory_inactive": 30,
            "total_accesses": 500,
        }

        api = MemoryAPI(mock_tools)
        result = api.stats()

        assert isinstance(result, MemoryStats)
        assert result.memory_count == 150
        assert result.memory_inactive == 30
        assert result.total_accesses == 500
        mock_tools.stats.assert_called_once()

    def test_stats_handles_dict_response(self, mock_tools):
        """stats parses dict response into MemoryStats."""
        mock_tools.stats.return_value = {
            "memory_count": 100,
            "memory_inactive": 20,
            "total_accesses": 300,
        }

        api = MemoryAPI(mock_tools)
        result = api.stats()

        assert isinstance(result, MemoryStats)
        assert result.memory_count == 100
        assert result.memory_inactive == 20
        assert result.total_accesses == 300

    def test_stats_computed_properties(self, mock_tools):
        """stats result exposes total_entries and active_ratio."""
        mock_tools.stats.return_value = {
            "memory_count": 75,
            "memory_inactive": 15,
            "total_accesses": 200,
        }

        api = MemoryAPI(mock_tools)
        result = api.stats()

        assert isinstance(result, MemoryStats)
        assert result.total_entries == 90
        assert result.active_ratio == pytest.approx(75 / 90)

    def test_stats_empty_response_uses_defaults(self, mock_tools):
        """stats handles empty/missing fields with safe defaults."""
        mock_tools.stats.return_value = {}

        api = MemoryAPI(mock_tools)
        result = api.stats()

        assert isinstance(result, MemoryStats)
        assert result.memory_count == 0
        assert result.memory_inactive == 0
        assert result.total_accesses == 0

    @pytest.mark.asyncio
    async def test_clear_all_success(self, mock_tools):
        """clear_all returns True on success."""
        mock_tools.clear_all.return_value = True

        api = MemoryAPI(mock_tools)
        result = await api.clear_all()

        assert result is True
        mock_tools.clear_all.assert_called_once()

    @pytest.mark.asyncio
    async def test_clear_all_failure(self, mock_tools):
        """clear_all returns False on failure."""
        mock_tools.clear_all.return_value = False

        api = MemoryAPI(mock_tools)
        result = await api.clear_all()

        assert result is False

    def test_is_available_true(self, mock_tools):
        """is_available returns True when memory is available."""
        mock_tools.is_available.return_value = True

        api = MemoryAPI(mock_tools)
        result = api.is_available()

        assert result is True
        mock_tools.is_available.assert_called_once()

    def test_is_available_false(self, mock_tools):
        """is_available returns False when memory is not available."""
        mock_tools.is_available.return_value = False

        api = MemoryAPI(mock_tools)
        result = api.is_available()

        assert result is False

    def test_is_available_no_method(self, mock_tools):
        """is_available returns True when method not present."""
        del mock_tools.is_available

        api = MemoryAPI(mock_tools)
        result = api.is_available()

        assert result is True


class TestMemoryAPIIntegration:
    """Integration tests for MemoryAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_full_memory_workflow(self):
        """Test complete workflow: index, search, stats, clear."""
        mock_tools = Mock()
        mock_tools.index = AsyncMock(return_value=True)
        mock_tools.search = AsyncMock(return_value=[
            {
                "id": "mem_auth_1",
                "content": "Always validate JWT tokens before processing",
                "priority": "critical",
                "tags": ["security", "auth"],
                "created_at": 1700000000,
            },
            {
                "id": "mem_auth_2",
                "content": "Use bcrypt for password hashing with cost factor 12",
                "priority": "high",
                "tags": ["security", "passwords"],
                "created_at": 1700000100,
            },
        ])
        mock_tools.stats = Mock(return_value={
            "memory_count": 150,
            "memory_inactive": 30,
            "total_accesses": 500,
        })
        mock_tools.clear_all = AsyncMock(return_value=True)

        api = MemoryAPI(mock_tools)

        # Step 1: Index
        assert await api.index("Always validate JWT tokens", "critical", tags=["security"]) is True
        assert await api.index("Use bcrypt for passwords", "high", tags=["security"]) is True

        # Step 2: Search (returns typed MemoryEntry instances directly)
        results = await api.search("authentication security")
        assert len(results) == 2
        assert all(isinstance(r, MemoryEntry) for r in results)

        # Step 3: Stats (sync, returns MemoryStats)
        stats = api.stats()
        assert isinstance(stats, MemoryStats)
        assert stats.memory_count == 150
        assert stats.total_entries == 180
        assert stats.active_ratio == pytest.approx(150 / 180)

        # Step 4: Clear
        assert await api.clear_all() is True

    @pytest.mark.asyncio
    async def test_priority_based_retrieval_workflow(self):
        """Test that different priorities are handled correctly."""
        mock_tools = Mock()
        mock_tools.index = AsyncMock(return_value=True)
        mock_tools.search = AsyncMock(return_value=[])

        api = MemoryAPI(mock_tools)

        # Index entries with different priorities
        priorities = ["critical", "high", "normal", "low"]
        for priority in priorities:
            await api.index(
                f"Memory with {priority} priority",
                priority,
                tags=[priority],
            )

        # Verify all were indexed with normalized priorities
        assert mock_tools.index.call_count == 4
        for i, call in enumerate(mock_tools.index.call_args_list):
            assert call[0][1] == priorities[i]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
