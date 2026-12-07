"""Production tests for irvin.historian module."""
import json
import pytest
from unittest.mock import AsyncMock, Mock

from irvin.historian import (
    HistorianAPI,
    _parse_entries_result,
    _safe_json_parse,
)
from irvin.exceptions import IrvinInternalError, IrvinValidationError
from irvin.types import HistorianEntry, HistorianQueryResult


class TestSafeJsonParse:
    """Tests for _safe_json_parse helper function."""

    def test_parse_valid_json_string(self):
        """Valid JSON string is parsed correctly."""
        raw = '{"query": "test", "narrative": "A story", "entries": []}'
        result = _safe_json_parse(raw)

        assert result == {"query": "test", "narrative": "A story", "entries": []}

    def test_return_dict_unchanged(self):
        """Already-parsed dict is returned as-is."""
        original = {"query": "test"}
        result = _safe_json_parse(original)

        assert result is original

    def test_invalid_json_raises_error(self):
        """Invalid JSON raises IrvinInternalError."""
        raw = "not valid json {"

        with pytest.raises(IrvinInternalError) as exc_info:
            _safe_json_parse(raw, context="historian narrative")

        assert "Failed to parse historian narrative" in str(exc_info.value)
        assert "not valid json" in str(exc_info.value)

    def test_empty_string_raises_error(self):
        """Empty string raises IrvinInternalError."""
        with pytest.raises(IrvinInternalError):
            _safe_json_parse("")

    def test_non_string_non_dict_returned_as_is(self):
        """Non-string, non-dict values are returned as-is by safe_json_parse."""
        result = _safe_json_parse(123)
        assert result == 123

    def test_long_json_truncated_in_error(self):
        """Long JSON is truncated in error message."""
        long_json = "x" * 500

        with pytest.raises(IrvinInternalError) as exc_info:
            _safe_json_parse(long_json)

        error_msg = str(exc_info.value)
        assert len(error_msg) < 400


class TestParseEntriesResult:
    """Tests for _parse_entries_result helper function."""

    def test_parse_json_string_list(self):
        """JSON string containing a list is parsed correctly."""
        raw = json.dumps([
            {
                "commit_hash": "abc123",
                "timestamp": 1700000000,
                "author": "dev",
                "message": "Fix bug",
                "symbols_changed": ["main"],
                "files_changed": ["src/main.rs"],
                "narrative": "Fixed a bug",
            }
        ])

        result = _parse_entries_result(raw, context="file history")

        assert len(result) == 1
        assert isinstance(result[0], HistorianEntry)
        assert result[0].commit_hash == "abc123"

    def test_parse_json_string_with_entries_key(self):
        """JSON string with entries key is parsed correctly."""
        raw = json.dumps({
            "entries": [
                {
                    "commit_hash": "def456",
                    "timestamp": 1700000100,
                    "author": "dev2",
                    "message": "Add feature",
                    "symbols_changed": [],
                    "files_changed": ["src/lib.rs"],
                    "narrative": "",
                }
            ]
        })

        result = _parse_entries_result(raw, context="symbol history")

        assert len(result) == 1
        assert result[0].commit_hash == "def456"

    def test_parse_list_of_dicts(self):
        """Direct list of dicts is parsed correctly."""
        raw = [
            {
                "commit_hash": "ghi789",
                "timestamp": 1700000200,
                "author": "dev3",
                "message": "Refactor",
                "symbols_changed": ["process"],
                "files_changed": ["src/engine.rs"],
                "narrative": "Refactored engine",
            }
        ]

        result = _parse_entries_result(raw, context="file history")

        assert len(result) == 1
        assert result[0].commit_hash == "ghi789"

    def test_parse_empty_json_list(self):
        """Empty JSON list returns empty result."""
        raw = "[]"
        result = _parse_entries_result(raw, context="test")

        assert result == []

    def test_parse_empty_list(self):
        """Empty list returns empty result."""
        result = _parse_entries_result([], context="test")

        assert result == []

    def test_parse_invalid_json_raises_error(self):
        """Invalid JSON string raises IrvinInternalError."""
        with pytest.raises(IrvinInternalError, match="Failed to parse"):
            _parse_entries_result("not json {", context="file history")

    def test_parse_unexpected_type_raises_error(self):
        """Unexpected result type raises IrvinInternalError."""
        with pytest.raises(IrvinInternalError, match="Unexpected result type"):
            _parse_entries_result(12345, context="test")

    def test_parse_multiple_entries(self):
        """Multiple entries are all parsed."""
        raw = json.dumps([
            {
                "commit_hash": f"hash{i}",
                "timestamp": 1700000000 + i,
                "author": f"dev{i}",
                "message": f"Commit {i}",
                "symbols_changed": [],
                "files_changed": [],
                "narrative": "",
            }
            for i in range(5)
        ])

        result = _parse_entries_result(raw, context="test")

        assert len(result) == 5
        for i, entry in enumerate(result):
            assert entry.commit_hash == f"hash{i}"


class TestHistorianAPI:
    """Tests for HistorianAPI class."""

    @pytest.fixture
    def mock_tools(self):
        """Create mock historian tools."""
        tools = Mock()
        tools.query_narrative = AsyncMock()
        tools.get_file_history = AsyncMock()
        tools.get_symbol_history = AsyncMock()
        tools.indexed_commits_count = Mock()
        tools.is_available = AsyncMock()
        return tools

    def test_init_stores_tools_reference(self, mock_tools):
        """HistorianAPI stores reference to engine tools."""
        api = HistorianAPI(mock_tools)

        assert api._tools is mock_tools

    @pytest.mark.asyncio
    async def test_query_narrative_success(self, mock_tools):
        """query_narrative returns HistorianQueryResult."""

        mock_tools.query_narrative = AsyncMock(return_value=json.dumps({
            "query": "Why was auth added?",
            "narrative": "The authentication module was added to secure API endpoints.",
            "entries": [
                {
                    "commit_hash": "abc123",
                    "timestamp": 1700000000,
                    "author": "dev",
                    "message": "Add authentication",
                    "symbols_changed": ["authenticate"],
                    "files_changed": ["src/auth.rs"],
                    "narrative": "Added auth module",
                }
            ],
            "count": 1,
        }))

        api = HistorianAPI(mock_tools)
        result = await api.query_narrative("Why was auth added?")

        assert isinstance(result, HistorianQueryResult)
        assert result.query == "Why was auth added?"
        assert "authentication" in result.narrative
        assert len(result.entries) == 1
        mock_tools.query_narrative.assert_called_once_with("Why was auth added?", 10)

    @pytest.mark.asyncio
    async def test_query_narrative_with_custom_top_k(self, mock_tools):
        """query_narrative respects custom top_k parameter."""

        mock_tools.query_narrative = AsyncMock(return_value=json.dumps({
            "query": "test",
            "narrative": "Story",
            "entries": [],
            "count": 0,
        }))

        api = HistorianAPI(mock_tools)
        await api.query_narrative("test", top_k=25)

        mock_tools.query_narrative.assert_called_once_with("test", 25)

    @pytest.mark.asyncio
    async def test_query_narrative_empty_query_raises_error(self, mock_tools):
        """query_narrative raises error on empty query."""

        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.query_narrative("")

        mock_tools.query_narrative.assert_not_called()

    @pytest.mark.asyncio
    async def test_query_narrative_whitespace_query_raises_error(self, mock_tools):
        """query_narrative raises error on whitespace-only query."""
        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.query_narrative("   ")

        mock_tools.query_narrative.assert_not_called()

    @pytest.mark.asyncio
    async def test_query_narrative_zero_top_k_raises_error(self, mock_tools):
        """query_narrative raises error on top_k < 1."""
        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.query_narrative("test", top_k=0)

        mock_tools.query_narrative.assert_not_called()

    @pytest.mark.asyncio
    async def test_query_narrative_negative_top_k_raises_error(self, mock_tools):
        """query_narrative raises error on negative top_k."""
        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.query_narrative("test", top_k=-5)

        mock_tools.query_narrative.assert_not_called()

    @pytest.mark.asyncio
    async def test_query_narrative_invalid_json_raises_error(self, mock_tools):
        """query_narrative raises error on invalid JSON response."""
        mock_tools.query_narrative = AsyncMock(return_value="invalid json {")

        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse historian narrative"):
            await api.query_narrative("test")

    @pytest.mark.asyncio
    async def test_get_file_history_json_string(self, mock_tools):
        """get_file_history parses JSON string response."""
        mock_tools.get_file_history = AsyncMock(return_value=json.dumps([
            {
                "commit_hash": "abc123",
                "timestamp": 1700000000,
                "author": "dev",
                "message": "Initial commit",
                "symbols_changed": [],
                "files_changed": ["src/main.rs"],
                "narrative": "",
            },
            {
                "commit_hash": "def456",
                "timestamp": 1700000100,
                "author": "dev2",
                "message": "Add feature",
                "symbols_changed": ["feature"],
                "files_changed": ["src/main.rs"],
                "narrative": "",
            },
        ]))

        api = HistorianAPI(mock_tools)
        result = await api.get_file_history("src/main.rs")

        assert len(result) == 2
        assert all(isinstance(e, HistorianEntry) for e in result)
        assert result[0].commit_hash == "abc123"
        assert result[1].commit_hash == "def456"
        mock_tools.get_file_history.assert_called_once_with("src/main.rs", 20)

    @pytest.mark.asyncio
    async def test_get_file_history_list_response(self, mock_tools):
        """get_file_history handles direct list response."""
        mock_tools.get_file_history = AsyncMock(return_value=[
            {
                "commit_hash": "ghi789",
                "timestamp": 1700000200,
                "author": "dev3",
                "message": "Refactor",
                "symbols_changed": [],
                "files_changed": ["src/lib.rs"],
                "narrative": "",
            }
        ])

        api = HistorianAPI(mock_tools)
        result = await api.get_file_history("src/lib.rs")

        assert len(result) == 1
        assert result[0].commit_hash == "ghi789"

    @pytest.mark.asyncio
    async def test_get_file_history_with_custom_top_k(self, mock_tools):
        """get_file_history respects custom top_k parameter."""
        mock_tools.get_file_history = AsyncMock(return_value="[]")

        api = HistorianAPI(mock_tools)
        await api.get_file_history("test.rs", top_k=50)

        mock_tools.get_file_history.assert_called_once_with("test.rs", 50)

    @pytest.mark.asyncio
    async def test_get_file_history_empty_path_raises_error(self, mock_tools):
        """get_file_history raises error on empty file_path."""
        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.get_file_history("")

        mock_tools.get_file_history.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_file_history_whitespace_path_raises_error(self, mock_tools):
        """get_file_history raises error on whitespace-only file_path."""
        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.get_file_history("   ")

        mock_tools.get_file_history.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_file_history_zero_top_k_raises_error(self, mock_tools):
        """get_file_history raises error on top_k < 1."""
        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.get_file_history("test.rs", top_k=0)

        mock_tools.get_file_history.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_file_history_invalid_json_raises_error(self, mock_tools):
        """get_file_history raises error on invalid JSON."""
        mock_tools.get_file_history = AsyncMock(return_value="broken json")

        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse file history"):
            await api.get_file_history("test.rs")

    @pytest.mark.asyncio
    async def test_get_symbol_history_json_string(self, mock_tools):
        """get_symbol_history parses JSON string response."""
        mock_tools.get_symbol_history = AsyncMock(return_value=json.dumps([
            {
                "commit_hash": "sym001",
                "timestamp": 1700000000,
                "author": "dev",
                "message": "Add authenticate function",
                "symbols_changed": ["authenticate"],
                "files_changed": ["src/auth.rs"],
                "narrative": "Added auth",
            },
            {
                "commit_hash": "sym002",
                "timestamp": 1700000100,
                "author": "dev2",
                "message": "Refactor authenticate",
                "symbols_changed": ["authenticate"],
                "files_changed": ["src/auth.rs"],
                "narrative": "Refactored",
            },
        ]))

        api = HistorianAPI(mock_tools)
        result = await api.get_symbol_history("authenticate")

        assert len(result) == 2
        assert all(isinstance(e, HistorianEntry) for e in result)
        assert result[0].commit_hash == "sym001"
        mock_tools.get_symbol_history.assert_called_once_with("authenticate", 20)

    @pytest.mark.asyncio
    async def test_get_symbol_history_list_response(self, mock_tools):
        """get_symbol_history handles direct list response."""
        mock_tools.get_symbol_history = AsyncMock(return_value=[
            {
                "commit_hash": "sym003",
                "timestamp": 1700000200,
                "author": "dev3",
                "message": "Update process",
                "symbols_changed": ["process"],
                "files_changed": ["src/engine.rs"],
                "narrative": "",
            }
        ])

        api = HistorianAPI(mock_tools)
        result = await api.get_symbol_history("process")

        assert len(result) == 1
        assert result[0].commit_hash == "sym003"

    @pytest.mark.asyncio
    async def test_get_symbol_history_with_custom_top_k(self, mock_tools):
        """get_symbol_history respects custom top_k parameter."""
        mock_tools.get_symbol_history = AsyncMock(return_value="[]")

        api = HistorianAPI(mock_tools)
        await api.get_symbol_history("test", top_k=30)

        mock_tools.get_symbol_history.assert_called_once_with("test", 30)

    @pytest.mark.asyncio
    async def test_get_symbol_history_empty_name_raises_error(self, mock_tools):
        """get_symbol_history raises error on empty symbol_name."""
        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="symbol_name cannot be empty"):
            await api.get_symbol_history("")

        mock_tools.get_symbol_history.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_symbol_history_whitespace_name_raises_error(self, mock_tools):
        """get_symbol_history raises error on whitespace-only symbol_name."""
        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="symbol_name cannot be empty"):
            await api.get_symbol_history("   ")

        mock_tools.get_symbol_history.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_symbol_history_zero_top_k_raises_error(self, mock_tools):
        """get_symbol_history raises error on top_k < 1."""
        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.get_symbol_history("test", top_k=0)

        mock_tools.get_symbol_history.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_symbol_history_invalid_json_raises_error(self, mock_tools):
        """get_symbol_history raises error on invalid JSON."""
        mock_tools.get_symbol_history = AsyncMock(return_value="not json")

        api = HistorianAPI(mock_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse symbol history"):
            await api.get_symbol_history("test")

    @pytest.mark.asyncio
    async def test_indexed_commits_count(self, mock_tools):
        """indexed_commits_count returns integer count."""
        mock_tools.indexed_commits_count = Mock(return_value=1500)

        api = HistorianAPI(mock_tools)
        result = api.indexed_commits_count()

        assert result == 1500
        mock_tools.indexed_commits_count.assert_called_once()

    @pytest.mark.asyncio
    async def test_indexed_commits_count_zero(self, mock_tools):
        """indexed_commits_count handles zero correctly."""
        mock_tools.indexed_commits_count = Mock(return_value=0)

        api = HistorianAPI(mock_tools)
        result = api.indexed_commits_count()

        assert result == 0




class TestHistorianAPIIntegration:
    """Integration tests for HistorianAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_query_and_explore_file_history(self):
        """Test workflow: query narrative then explore specific file."""
        mock_tools = Mock()

        # Narrative query returns a result mentioning src/auth.rs
        mock_tools.query_narrative = AsyncMock(return_value=json.dumps({
            "query": "authentication changes",
            "narrative": "The authentication module was added in commit abc123 and later refactored.",
            "entries": [
                {
                    "commit_hash": "abc123",
                    "timestamp": 1700000000,
                    "author": "dev",
                    "message": "Add authentication module",
                    "symbols_changed": ["authenticate", "validate_token"],
                    "files_changed": ["src/auth.rs"],
                    "narrative": "Added auth",
                }
            ],
            "count": 1,
        }))

        # File history for src/auth.rs
        mock_tools.get_file_history = AsyncMock(return_value=json.dumps([
            {
                "commit_hash": "abc123",
                "timestamp": 1700000000,
                "author": "dev",
                "message": "Add authentication module",
                "symbols_changed": ["authenticate", "validate_token"],
                "files_changed": ["src/auth.rs"],
                "narrative": "Added auth",
            },
            {
                "commit_hash": "def456",
                "timestamp": 1700001000,
                "author": "dev2",
                "message": "Refactor authentication for async",
                "symbols_changed": ["authenticate"],
                "files_changed": ["src/auth.rs"],
                "narrative": "Made async",
            },
        ]))

        api = HistorianAPI(mock_tools)

        # First, query for authentication changes
        narrative_result = await api.query_narrative("authentication changes")
        assert len(narrative_result.entries) == 1
        assert "src/auth.rs" in narrative_result.entries[0].files_changed

        # Then, explore the file history
        file_history = await api.get_file_history("src/auth.rs")
        assert len(file_history) == 2
        assert file_history[0].commit_hash == "abc123"
        assert file_history[1].commit_hash == "def456"

    @pytest.mark.asyncio
    async def test_symbol_history_with_commit_count(self):
        """Test workflow: check commit count then query symbol."""
        mock_tools = Mock()

        mock_tools.indexed_commits_count = Mock(return_value=500)
        mock_tools.get_symbol_history = AsyncMock(return_value=json.dumps([
            {
                "commit_hash": f"commit{i}",
                "timestamp": 1700000000 + i * 100,
                "author": f"dev{i % 3}",
                "message": f"Update process function #{i}",
                "symbols_changed": ["process"],
                "files_changed": ["src/engine.rs"],
                "narrative": "",
            }
            for i in range(10)
        ]))

        api = HistorianAPI(mock_tools)

        # Check how many commits are indexed
        count = api.indexed_commits_count()
        assert count == 500

        # Query symbol history
        history = await api.get_symbol_history("process", top_k=10)
        assert len(history) == 10
        assert all(e.commit_hash.startswith("commit") for e in history)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
