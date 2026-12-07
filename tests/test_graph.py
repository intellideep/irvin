"""Production tests for the irvin.graph module covering dataclasses, API methods, and integration workflows."""
import json

import pytest
from unittest.mock import AsyncMock, Mock

from irvin.graph import (
    CodeLocation,
    GraphAPI,
    GraphNode,
    GraphStats,
)
from irvin._json import safe_json_dict
from irvin.exceptions import IrvinInternalError, IrvinValidationError


class TestSafeJsonDict:
    """Tests for the safe JSON parsing helper used internally by GraphAPI."""

    def test_parse_valid_json_string(self):
        """A valid JSON string is parsed into a dictionary correctly."""
        raw = '{"nodes": [], "edges": 0}'
        result = safe_json_dict(raw)

        assert result == {"nodes": [], "edges": 0}

    def test_return_dict_unchanged(self):
        """An already parsed dictionary is returned exactly as it was provided."""
        original = {"nodes": []}
        result = safe_json_dict(original)

        assert result is original

    def test_invalid_json_raises_error(self):
        """Malformed JSON strings raise an IrvinInternalError with context."""
        raw = "not valid json {"

        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict(raw, context="graph query")

        assert "Failed to parse graph query" in str(exc_info.value)
        assert "not valid json" in str(exc_info.value)

    def test_empty_string_raises_error(self):
        """An empty string is treated as invalid JSON and raises an error."""
        with pytest.raises(IrvinInternalError):
            safe_json_dict("")

    def test_non_string_non_dict_wrapped(self):
        """Values that are neither strings nor dictionaries are wrapped in a raw key."""
        result = safe_json_dict(123)
        assert result == {"raw": 123}

    def test_long_json_truncated_in_error(self):
        """Extremely long invalid JSON payloads are truncated in the error message."""
        long_json = "x" * 500

        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict(long_json)

        error_msg = str(exc_info.value)
        assert len(error_msg) < 400


class TestGraphNode:
    """Tests for the GraphNode dataclass representing code entities."""

    def test_from_dict_complete(self):
        """A GraphNode can be constructed from a fully populated dictionary."""
        data = {
            "id": "func:main.rs:main",
            "name": "main",
            "entity_type": "function",
            "file_path": "src/main.rs",
            "line_start": 10,
            "line_end": 25,
            "signature": "fn main() -> Result<(), Error>",
        }

        node = GraphNode.from_dict(data)

        assert node.id == "func:main.rs:main"
        assert node.name == "main"
        assert node.entity_type == "function"
        assert node.file_path == "src/main.rs"
        assert node.line_start == 10
        assert node.line_end == 25
        assert node.signature == "fn main() -> Result<(), Error>"

    def test_from_dict_minimal(self):
        """A GraphNode gracefully handles missing optional fields by applying defaults."""
        data = {
            "id": "file:main.rs",
            "name": "main.rs",
            "entity_type": "file",
            "file_path": "src/main.rs",
        }

        node = GraphNode.from_dict(data)

        assert node.id == "file:main.rs"
        assert node.line_start == 0
        assert node.line_end == 0
        assert node.signature == ""

    def test_to_dict(self):
        """A GraphNode can be serialized back into a dictionary for JSON transport."""
        node = GraphNode(
            id="class:auth.rs:Auth",
            name="Auth",
            entity_type="class",
            file_path="src/auth.rs",
            line_start=5,
            line_end=50,
            signature="pub struct Auth",
        )

        data = node.to_dict()

        assert data["id"] == "class:auth.rs:Auth"
        assert data["name"] == "Auth"
        assert data["entity_type"] == "class"
        assert data["line_start"] == 5

    def test_is_file_property(self):
        """The is_file property correctly identifies file entity types."""
        file_node = GraphNode(
            id="file:test.rs", name="test.rs", entity_type="file", file_path="test.rs"
        )
        func_node = GraphNode(
            id="func:test.rs:main", name="main", entity_type="function", file_path="test.rs"
        )

        assert file_node.is_file is True
        assert func_node.is_file is False

    def test_is_function_property(self):
        """The is_function property correctly identifies function entity types."""
        func_node = GraphNode(
            id="func:test.rs:main", name="main", entity_type="function", file_path="test.rs"
        )
        class_node = GraphNode(
            id="class:test.rs:Auth", name="Auth", entity_type="class", file_path="test.rs"
        )

        assert func_node.is_function is True
        assert class_node.is_function is False

    def test_is_class_property(self):
        """The is_class property correctly identifies class and struct entity types."""
        class_node = GraphNode(
            id="class:test.rs:Auth", name="Auth", entity_type="class", file_path="test.rs"
        )
        func_node = GraphNode(
            id="func:test.rs:main", name="main", entity_type="function", file_path="test.rs"
        )

        assert class_node.is_class is True
        assert func_node.is_class is False

    def test_round_trip_conversion(self):
        """A GraphNode survives a complete serialization and deserialization round trip."""
        original = GraphNode(
            id="func:test.rs:process",
            name="process",
            entity_type="function",
            file_path="src/test.rs",
            line_start=100,
            line_end=150,
            signature="pub fn process(data: &[u8]) -> Result<Vec<u8>, Error>",
        )

        data = original.to_dict()
        restored = GraphNode.from_dict(data)

        assert restored.id == original.id
        assert restored.name == original.name
        assert restored.entity_type == original.entity_type
        assert restored.signature == original.signature


class TestCodeLocation:
    """Tests for the CodeLocation dataclass representing search and resolution results."""

    def test_from_dict_complete(self):
        """A CodeLocation can be created from a fully populated dictionary."""
        data = {
            "file_path": "src/main.rs",
            "line": 42,
            "column": 10,
            "symbol": "main",
            "source": "lsp",
        }

        location = CodeLocation.from_dict(data)

        assert location.file_path == "src/main.rs"
        assert location.line == 42
        assert location.column == 10
        assert location.symbol == "main"
        assert location.source == "lsp"

    def test_from_dict_minimal(self):
        """A CodeLocation handles missing optional fields like symbol and source."""
        data = {
            "file_path": "src/lib.rs",
            "line": 10,
            "column": 5,
        }

        location = CodeLocation.from_dict(data)

        assert location.file_path == "src/lib.rs"
        assert location.symbol is None
        assert location.source == "unknown"

    def test_to_dict(self):
        """A CodeLocation can be converted to a dictionary representation."""
        location = CodeLocation(
            file_path="src/auth.rs",
            line=25,
            column=8,
            symbol="authenticate",
            source="graph",
        )

        data = location.to_dict()

        assert data["file_path"] == "src/auth.rs"
        assert data["line"] == 25
        assert data["symbol"] == "authenticate"
        assert data["source"] == "graph"

    def test_display_property(self):
        """The display property formats the path, line, and column into a standard string."""
        location = CodeLocation(file_path="src/main.rs", line=42, column=10)

        assert location.display == "src/main.rs:42:10"

    def test_display_location_alias(self):
        """The display_location property is an alias for display."""
        location = CodeLocation(file_path="src/main.rs", line=42, column=10)

        assert location.display_location == location.display

    def test_from_ffi_with_attributes(self):
        """CodeLocation.from_ffi extracts attributes from a Rust FFI object."""
        mock_ffi = Mock()
        mock_ffi.file_path = "src/engine.rs"
        mock_ffi.line = 55
        mock_ffi.column = 4
        mock_ffi.symbol = "run_loop"
        mock_ffi.source = "hybrid"

        location = CodeLocation.from_ffi(mock_ffi)

        assert location.file_path == "src/engine.rs"
        assert location.line == 55
        assert location.column == 4
        assert location.symbol == "run_loop"
        assert location.source == "hybrid"

    def test_from_ffi_with_missing_attributes(self):
        """CodeLocation.from_ffi uses safe defaults for missing attributes."""
        mock_ffi = Mock(spec=[])
        mock_ffi.file_path = "test.py"
        mock_ffi.line = 1
        mock_ffi.column = 0

        location = CodeLocation.from_ffi(mock_ffi)

        assert location.file_path == "test.py"
        assert location.line == 1
        assert location.symbol is None
        assert location.source == "unknown"

    def test_round_trip_conversion(self):
        """A CodeLocation survives dictionary conversion without losing data."""
        original = CodeLocation(
            file_path="src/test.rs",
            line=100,
            column=5,
            symbol="test_function",
            source="search",
        )

        data = original.to_dict()
        restored = CodeLocation.from_dict(data)

        assert restored.file_path == original.file_path
        assert restored.line == original.line
        assert restored.symbol == original.symbol


class TestGraphStats:
    """Tests for the GraphStats dataclass representing graph metrics."""

    def test_from_dict(self):
        """GraphStats can be created from a dictionary containing node and edge counts."""
        data = {"nodes": 1500, "edges": 3200}
        stats = GraphStats.from_dict(data)

        assert stats.nodes == 1500
        assert stats.edges == 3200

    def test_from_dict_missing_fields(self):
        """GraphStats handles missing fields by defaulting to zero."""
        data = {}
        stats = GraphStats.from_dict(data)

        assert stats.nodes == 0
        assert stats.edges == 0

    def test_to_dict(self):
        """GraphStats can be converted back to a dictionary."""
        stats = GraphStats(nodes=500, edges=1200)
        data = stats.to_dict()

        assert data["nodes"] == 500
        assert data["edges"] == 1200

    def test_average_degree_with_nodes(self):
        """The average_degree property calculates the correct ratio when nodes exist."""
        stats = GraphStats(nodes=100, edges=250)
        assert stats.average_degree == 2.5

    def test_average_degree_zero_nodes(self):
        """The average_degree property safely returns zero when there are no nodes."""
        stats = GraphStats(nodes=0, edges=100)
        assert stats.average_degree == 0.0

    def test_round_trip_conversion(self):
        """GraphStats survives a serialization round trip."""
        original = GraphStats(nodes=1000, edges=2500)
        data = original.to_dict()
        restored = GraphStats.from_dict(data)

        assert restored.nodes == original.nodes
        assert restored.edges == original.edges


class TestGraphAPI:
    """Tests for the GraphAPI class wrapping the Rust FFI boundary."""

    @pytest.fixture
    def mock_graph_tools(self):
        """Creates a mock object simulating the Rust GraphTools FFI."""
        tools = Mock()
        tools.query = AsyncMock()
        tools.stats = Mock()
        tools.search = AsyncMock()
        tools.start_watching = AsyncMock()
        tools.stop_watching = AsyncMock()
        tools.index_repository = AsyncMock()
        tools.find_definition = AsyncMock()
        tools.find_references = AsyncMock()
        return tools

    def test_init_stores_tools_reference(self, mock_graph_tools):
        """The GraphAPI constructor correctly stores the reference to the underlying tools."""
        api = GraphAPI(mock_graph_tools)
        assert api._graph is mock_graph_tools

    @pytest.mark.asyncio
    async def test_query_success(self, mock_graph_tools):
        """The query method returns a list of GraphNode instances."""
        mock_graph_tools.query.return_value = [
            {
                "id": "func:main.rs:main",
                "name": "main",
                "entity_type": "function",
                "file_path": "src/main.rs",
            }
        ]

        api = GraphAPI(mock_graph_tools)
        result = await api.query(["main"])

        assert len(result) == 1
        assert isinstance(result[0], GraphNode)
        assert result[0].name == "main"
        mock_graph_tools.query.assert_called_once_with(["main"], 2)

    @pytest.mark.asyncio
    async def test_query_with_custom_depth(self, mock_graph_tools):
        """The query method respects a custom depth parameter when provided."""
        mock_graph_tools.query.return_value = []

        api = GraphAPI(mock_graph_tools)
        await api.query(["test"], depth=5)

        mock_graph_tools.query.assert_called_once_with(["test"], 5)

    @pytest.mark.asyncio
    async def test_query_default_depth_is_two(self, mock_graph_tools):
        """The query method uses depth=2 when not specified."""
        mock_graph_tools.query.return_value = []

        api = GraphAPI(mock_graph_tools)
        await api.query(["seed"])

        mock_graph_tools.query.assert_called_once_with(["seed"], 2)

    @pytest.mark.asyncio
    async def test_query_empty_seeds_raises_error(self, mock_graph_tools):
        """The query method rejects an empty list of seeds with a validation error."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="seeds cannot be empty"):
            await api.query([])

        mock_graph_tools.query.assert_not_called()

    @pytest.mark.asyncio
    async def test_query_negative_depth_raises_error(self, mock_graph_tools):
        """The query method rejects negative depth values."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="depth cannot be negative"):
            await api.query(["test"], depth=-1)

        mock_graph_tools.query.assert_not_called()

    @pytest.mark.asyncio
    async def test_query_zero_depth_is_allowed(self, mock_graph_tools):
        """The query method accepts depth=0 (only the seed nodes themselves)."""
        mock_graph_tools.query.return_value = []

        api = GraphAPI(mock_graph_tools)
        await api.query(["test"], depth=0)

        mock_graph_tools.query.assert_called_once_with(["test"], 0)

    @pytest.mark.asyncio
    async def test_query_handles_json_string_response(self, mock_graph_tools):
        """The query method parses a JSON string response from the FFI."""
        mock_graph_tools.query.return_value = json.dumps({
            "nodes": [
                {
                    "id": "func:test.rs:process",
                    "name": "process",
                    "entity_type": "function",
                    "file_path": "src/test.rs",
                    "line_start": 10,
                    "line_end": 20,
                }
            ]
        })

        api = GraphAPI(mock_graph_tools)
        result = await api.query(["process"])

        assert len(result) == 1
        assert isinstance(result[0], GraphNode)
        assert result[0].name == "process"
        assert result[0].is_function is True

    @pytest.mark.asyncio
    async def test_query_handles_dict_response(self, mock_graph_tools):
        """The query method parses a dict response with a nodes key."""
        mock_graph_tools.query.return_value = {
            "nodes": [
                {
                    "id": "class:auth.rs:Auth",
                    "name": "Auth",
                    "entity_type": "class",
                    "file_path": "src/auth.rs",
                }
            ]
        }

        api = GraphAPI(mock_graph_tools)
        result = await api.query(["Auth"])

        assert len(result) == 1
        assert result[0].is_class is True

    @pytest.mark.asyncio
    async def test_query_invalid_json_raises_error(self, mock_graph_tools):
        """The query method raises an internal error if the engine returns malformed JSON."""
        mock_graph_tools.query.return_value = "invalid json {"

        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse"):
            await api.query(["test"])

    def test_stats_success(self, mock_graph_tools):
        """The stats method is synchronous and returns a GraphStats instance."""
        mock_graph_tools.stats.return_value = {"nodes": 1500, "edges": 3200}

        api = GraphAPI(mock_graph_tools)
        result = api.stats()

        assert isinstance(result, GraphStats)
        assert result.nodes == 1500
        assert result.edges == 3200
        mock_graph_tools.stats.assert_called_once()

    def test_stats_json_string_response(self, mock_graph_tools):
        """The stats method parses a JSON string response."""
        mock_graph_tools.stats.return_value = json.dumps({"nodes": 500, "edges": 1200})

        api = GraphAPI(mock_graph_tools)
        result = api.stats()

        assert isinstance(result, GraphStats)
        assert result.nodes == 500
        assert result.edges == 1200
        assert result.average_degree == 2.4

    def test_stats_dict_response(self, mock_graph_tools):
        """The stats method handles a dict response directly."""
        mock_graph_tools.stats.return_value = {"nodes": 100, "edges": 250}

        api = GraphAPI(mock_graph_tools)
        result = api.stats()

        assert isinstance(result, GraphStats)
        assert result.nodes == 100
        assert result.edges == 250

    def test_stats_fallback_for_unexpected_type(self, mock_graph_tools):
        """The stats method returns empty GraphStats for unexpected response types."""
        mock_graph_tools.stats.return_value = 42

        api = GraphAPI(mock_graph_tools)
        result = api.stats()

        assert isinstance(result, GraphStats)
        assert result.nodes == 0
        assert result.edges == 0

    @pytest.mark.asyncio
    async def test_search_success(self, mock_graph_tools):
        """The search method returns a list of CodeLocation instances."""
        mock_location = Mock()
        mock_location.file_path = "src/main.rs"
        mock_location.line = 42
        mock_location.column = 10
        mock_location.symbol = "main"
        mock_location.source = "lsp"

        mock_graph_tools.search.return_value = [mock_location]

        api = GraphAPI(mock_graph_tools)
        result = await api.search("main function")

        assert len(result) == 1
        assert isinstance(result[0], CodeLocation)
        assert result[0].file_path == "src/main.rs"
        assert result[0].line == 42
        assert result[0].symbol == "main"
        mock_graph_tools.search.assert_called_once_with("main function", 10)

    @pytest.mark.asyncio
    async def test_search_with_custom_top_k(self, mock_graph_tools):
        """The search method passes the custom top_k limit to the underlying engine."""
        mock_graph_tools.search.return_value = []

        api = GraphAPI(mock_graph_tools)
        await api.search("test", top_k=20)

        mock_graph_tools.search.assert_called_once_with("test", 20)

    @pytest.mark.asyncio
    async def test_search_default_top_k_is_ten(self, mock_graph_tools):
        """The search method uses top_k=10 when not specified."""
        mock_graph_tools.search.return_value = []

        api = GraphAPI(mock_graph_tools)
        await api.search("query")

        mock_graph_tools.search.assert_called_once_with("query", 10)

    @pytest.mark.asyncio
    async def test_search_empty_query_raises_error(self, mock_graph_tools):
        """The search method rejects empty query strings."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.search("")

        mock_graph_tools.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_whitespace_query_raises_error(self, mock_graph_tools):
        """The search method rejects queries that consist only of whitespace."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.search("   ")

        mock_graph_tools.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_zero_top_k_raises_error(self, mock_graph_tools):
        """The search method rejects a top_k value of zero."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.search("test", top_k=0)

        mock_graph_tools.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_negative_top_k_raises_error(self, mock_graph_tools):
        """The search method rejects negative top_k values."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.search("test", top_k=-5)

        mock_graph_tools.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_empty_results(self, mock_graph_tools):
        """The search method returns an empty list when no results are found."""
        mock_graph_tools.search.return_value = []

        api = GraphAPI(mock_graph_tools)
        result = await api.search("nonexistent")

        assert result == []

    @pytest.mark.asyncio
    async def test_search_handles_dict_results(self, mock_graph_tools):
        """The search method handles dict results from the FFI."""
        mock_graph_tools.search.return_value = [
            {
                "file_path": "src/auth.rs",
                "line": 25,
                "column": 8,
                "symbol": "authenticate",
                "source": "graph",
            }
        ]

        api = GraphAPI(mock_graph_tools)
        result = await api.search("authenticate")

        assert len(result) == 1
        assert isinstance(result[0], CodeLocation)
        assert result[0].file_path == "src/auth.rs"
        assert result[0].symbol == "authenticate"

    @pytest.mark.asyncio
    async def test_find_definition_success(self, mock_graph_tools):
        """find_definition returns a CodeLocation when the definition is found."""
        mock_graph_tools.find_definition.return_value = Mock(
            file_path="src/auth.rs",
            line=25,
            column=8,
            symbol="authenticate",
            source="lsp",
        )

        api = GraphAPI(mock_graph_tools)
        result = await api.find_definition("authenticate", "src/main.rs")

        assert isinstance(result, CodeLocation)
        assert result.file_path == "src/auth.rs"
        assert result.symbol == "authenticate"
        mock_graph_tools.find_definition.assert_called_once_with("authenticate", "src/main.rs")

    @pytest.mark.asyncio
    async def test_find_definition_not_found(self, mock_graph_tools):
        """find_definition returns None when the symbol definition cannot be located."""
        mock_graph_tools.find_definition.return_value = None

        api = GraphAPI(mock_graph_tools)
        result = await api.find_definition("nonexistent", "src/main.rs")

        assert result is None

    @pytest.mark.asyncio
    async def test_find_definition_without_from_file(self, mock_graph_tools):
        """find_definition works without a from_file context."""
        mock_graph_tools.find_definition.return_value = Mock(
            file_path="src/lib.rs",
            line=10,
            column=0,
            symbol="helper",
            source="graph",
        )

        api = GraphAPI(mock_graph_tools)
        result = await api.find_definition("helper")

        assert isinstance(result, CodeLocation)
        mock_graph_tools.find_definition.assert_called_once_with("helper", None)

    @pytest.mark.asyncio
    async def test_find_definition_empty_symbol_raises_error(self, mock_graph_tools):
        """find_definition raises error on empty symbol."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="symbol cannot be empty"):
            await api.find_definition("")

        mock_graph_tools.find_definition.assert_not_called()

    @pytest.mark.asyncio
    async def test_find_definition_whitespace_symbol_raises_error(self, mock_graph_tools):
        """find_definition raises error on whitespace-only symbol."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="symbol cannot be empty"):
            await api.find_definition("   ")

        mock_graph_tools.find_definition.assert_not_called()

    @pytest.mark.asyncio
    async def test_find_references_success(self, mock_graph_tools):
        """find_references returns a list of CodeLocation instances."""
        mock_graph_tools.find_references.return_value = [
            Mock(file_path="src/main.rs", line=10, column=5, symbol="helper", source="lsp"),
            Mock(file_path="src/lib.rs", line=20, column=8, symbol="helper", source="graph"),
        ]

        api = GraphAPI(mock_graph_tools)
        results = await api.find_references("helper", "src/utils.rs")

        assert len(results) == 2
        assert all(isinstance(r, CodeLocation) for r in results)
        assert results[0].file_path == "src/main.rs"
        assert results[1].file_path == "src/lib.rs"
        mock_graph_tools.find_references.assert_called_once_with("helper", "src/utils.rs")

    @pytest.mark.asyncio
    async def test_find_references_empty_result(self, mock_graph_tools):
        """find_references returns an empty list when no references are found."""
        mock_graph_tools.find_references.return_value = []

        api = GraphAPI(mock_graph_tools)
        results = await api.find_references("unused", "src/main.rs")

        assert results == []

    @pytest.mark.asyncio
    async def test_find_references_none_result(self, mock_graph_tools):
        """find_references returns an empty list when FFI returns None."""
        mock_graph_tools.find_references.return_value = None

        api = GraphAPI(mock_graph_tools)
        results = await api.find_references("missing")

        assert results == []

    @pytest.mark.asyncio
    async def test_find_references_empty_symbol_raises_error(self, mock_graph_tools):
        """find_references raises error on empty symbol."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="symbol cannot be empty"):
            await api.find_references("")

        mock_graph_tools.find_references.assert_not_called()

    @pytest.mark.asyncio
    async def test_find_references_whitespace_symbol_raises_error(self, mock_graph_tools):
        """find_references raises error on whitespace-only symbol."""
        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinValidationError, match="symbol cannot be empty"):
            await api.find_references("   ")

        mock_graph_tools.find_references.assert_not_called()

    @pytest.mark.asyncio
    async def test_index_repository_default_extensions(self, mock_graph_tools):
        """index_repository uses default extensions when none are provided."""
        mock_graph_tools.index_repository.return_value = 42

        api = GraphAPI(mock_graph_tools)
        result = await api.index_repository()

        assert result == 42
        mock_graph_tools.index_repository.assert_called_once()
        call_args = mock_graph_tools.index_repository.call_args[0][0]
        assert "py" in call_args
        assert "rs" in call_args
        assert "js" in call_args

    @pytest.mark.asyncio
    async def test_index_repository_custom_extensions(self, mock_graph_tools):
        """index_repository passes custom extensions to the FFI."""
        mock_graph_tools.index_repository.return_value = 10

        api = GraphAPI(mock_graph_tools)
        result = await api.index_repository(["py", "rs"])

        assert result == 10
        mock_graph_tools.index_repository.assert_called_once_with(["py", "rs"])

    @pytest.mark.asyncio
    async def test_index_repository_handles_json_response(self, mock_graph_tools):
        """index_repository parses a JSON string response with an indexed key."""
        mock_graph_tools.index_repository.return_value = json.dumps({"indexed": 25})

        api = GraphAPI(mock_graph_tools)
        result = await api.index_repository()

        assert result == 25

    @pytest.mark.asyncio
    async def test_index_repository_handles_int_response(self, mock_graph_tools):
        """index_repository handles a direct integer response."""
        mock_graph_tools.index_repository.return_value = 15

        api = GraphAPI(mock_graph_tools)
        result = await api.index_repository()

        assert result == 15

    @pytest.mark.asyncio
    async def test_start_watching_success(self, mock_graph_tools):
        """The start_watching method returns True when the watcher started."""
        mock_graph_tools.start_watching.return_value = True

        api = GraphAPI(mock_graph_tools)
        result = await api.start_watching()

        assert result is True
        mock_graph_tools.start_watching.assert_called_once_with(None)

    @pytest.mark.asyncio
    async def test_start_watching_with_custom_debounce(self, mock_graph_tools):
        """The start_watching method passes custom debounce seconds."""
        mock_graph_tools.start_watching.return_value = True

        api = GraphAPI(mock_graph_tools)
        result = await api.start_watching(debounce_seconds=3.0)

        assert result is True
        mock_graph_tools.start_watching.assert_called_once_with(3.0)

    @pytest.mark.asyncio
    async def test_start_watching_handles_json_string(self, mock_graph_tools):
        """The start_watching method parses a JSON string response."""
        mock_graph_tools.start_watching.return_value = json.dumps({"success": True})

        api = GraphAPI(mock_graph_tools)
        result = await api.start_watching()

        assert result is True

    @pytest.mark.asyncio
    async def test_start_watching_handles_bool_response(self, mock_graph_tools):
        """The start_watching method handles a direct boolean response."""
        mock_graph_tools.start_watching.return_value = True

        api = GraphAPI(mock_graph_tools)
        result = await api.start_watching()

        assert result is True

    @pytest.mark.asyncio
    async def test_start_watching_invalid_json_raises_error(self, mock_graph_tools):
        """The start_watching method raises an error if the engine returns malformed JSON."""
        mock_graph_tools.start_watching.return_value = "invalid json {"

        api = GraphAPI(mock_graph_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse"):
            await api.start_watching()

    @pytest.mark.asyncio
    async def test_stop_watching_success(self, mock_graph_tools):
        """The stop_watching method returns True when the watcher stopped."""
        mock_graph_tools.stop_watching.return_value = True

        api = GraphAPI(mock_graph_tools)
        result = await api.stop_watching()

        assert result is True
        mock_graph_tools.stop_watching.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_watching_handles_json_string(self, mock_graph_tools):
        """The stop_watching method parses a JSON string response."""
        mock_graph_tools.stop_watching.return_value = json.dumps({"success": True})

        api = GraphAPI(mock_graph_tools)
        result = await api.stop_watching()

        assert result is True

    @pytest.mark.asyncio
    async def test_stop_watching_already_stopped(self, mock_graph_tools):
        """The stop_watching method returns True even if the watcher was not running."""
        mock_graph_tools.stop_watching.return_value = True

        api = GraphAPI(mock_graph_tools)
        result = await api.stop_watching()

        assert result is True


class TestGraphAPIIntegration:
    """Integration tests simulating realistic workflows using the GraphAPI."""

    @pytest.mark.asyncio
    async def test_query_and_analyze_dependencies(self):
        """Simulates querying the graph for a function and analyzing the returned typed nodes."""
        mock_tools = Mock()

        mock_tools.query = AsyncMock(return_value=[
            {
                "id": "func:main.rs:process_data",
                "name": "process_data",
                "entity_type": "function",
                "file_path": "src/main.rs",
                "line_start": 50,
                "line_end": 75,
                "signature": "fn process_data(input: &[u8]) -> Result<Vec<u8>, Error>",
            },
            {
                "id": "func:utils.rs:validate",
                "name": "validate",
                "entity_type": "function",
                "file_path": "src/utils.rs",
                "line_start": 10,
                "line_end": 20,
            },
        ])

        mock_tools.stats = Mock(return_value={"nodes": 1500, "edges": 3200})

        api = GraphAPI(mock_tools)

        nodes = await api.query(["process_data"], depth=2)
        assert len(nodes) == 2
        assert all(isinstance(n, GraphNode) for n in nodes)

        functions = [n for n in nodes if n.is_function]
        assert len(functions) == 2

        process_func = next(n for n in functions if n.name == "process_data")
        assert process_func.line_start == 50
        assert "Result<Vec<u8>, Error>" in process_func.signature

        # stats is synchronous
        stats = api.stats()
        assert isinstance(stats, GraphStats)
        assert stats.nodes == 1500
        assert stats.average_degree > 2.0

    @pytest.mark.asyncio
    async def test_search_and_navigate_to_location(self):
        """Simulates searching for code and using the results to query the graph further."""
        mock_tools = Mock()

        mock_tools.search = AsyncMock(return_value=[
            Mock(
                file_path="src/auth.rs",
                line=42,
                column=10,
                symbol="authenticate",
                source="lsp",
            ),
            Mock(
                file_path="src/auth.rs",
                line=85,
                column=5,
                symbol="validate_token",
                source="graph",
            ),
        ])

        api = GraphAPI(mock_tools)

        locations = await api.search("authentication", top_k=10)
        assert len(locations) == 2
        assert all(isinstance(loc, CodeLocation) for loc in locations)

        first_location = locations[0]
        assert first_location.symbol == "authenticate"
        assert first_location.display == "src/auth.rs:42:10"

        mock_tools.query = AsyncMock(return_value=[
            {
                "id": "func:auth.rs:authenticate",
                "name": "authenticate",
                "entity_type": "function",
                "file_path": first_location.file_path,
            }
        ])

        nodes = await api.query([first_location.symbol])
        assert len(nodes) == 1
        assert nodes[0].file_path == first_location.file_path

    @pytest.mark.asyncio
    async def test_find_definition_then_references(self):
        """Simulates finding a definition and then locating all its references."""
        mock_tools = Mock()

        mock_tools.find_definition = AsyncMock(return_value=Mock(
            file_path="src/auth.rs",
            line=25,
            column=8,
            symbol="authenticate",
            source="lsp",
        ))

        mock_tools.find_references = AsyncMock(return_value=[
            Mock(file_path="src/main.rs", line=10, column=5, symbol="authenticate", source="lsp"),
            Mock(file_path="src/api.rs", line=42, column=12, symbol="authenticate", source="graph"),
        ])

        api = GraphAPI(mock_tools)

        # Find definition
        definition = await api.find_definition("authenticate", "src/main.rs")
        assert definition is not None
        assert definition.file_path == "src/auth.rs"
        assert definition.line == 25

        # Find all references
        references = await api.find_references("authenticate", definition.file_path)
        assert len(references) == 2
        assert references[0].file_path == "src/main.rs"
        assert references[1].file_path == "src/api.rs"

    @pytest.mark.asyncio
    async def test_index_then_search_workflow(self):
        """Simulates indexing the repository and then performing a search."""
        mock_tools = Mock()

        mock_tools.index_repository = AsyncMock(return_value=75)
        mock_tools.search = AsyncMock(return_value=[
            Mock(
                file_path="src/main.rs",
                line=1,
                column=0,
                symbol="main",
                source="search",
            ),
        ])

        api = GraphAPI(mock_tools)

        # Index
        indexed = await api.index_repository(["py", "rs"])
        assert indexed == 75

        # Search
        results = await api.search("main function")
        assert len(results) == 1
        assert results[0].symbol == "main"

    @pytest.mark.asyncio
    async def test_watching_lifecycle(self):
        """Simulates starting and stopping the file watcher."""
        mock_tools = Mock()
        mock_tools.start_watching = AsyncMock(return_value=True)
        mock_tools.stop_watching = AsyncMock(return_value=True)

        api = GraphAPI(mock_tools)

        # Start watching
        started = await api.start_watching(debounce_seconds=2.0)
        assert started is True
        mock_tools.start_watching.assert_called_once_with(2.0)

        # Stop watching
        stopped = await api.stop_watching()
        assert stopped is True
        mock_tools.stop_watching.assert_called_once()

    @pytest.mark.asyncio
    async def test_full_exploration_workflow(self):
        """Simulates a complete graph exploration: index, stats, query, search."""
        mock_tools = Mock()

        # index_repository
        mock_tools.index_repository = AsyncMock(return_value=120)

        # stats (synchronous)
        mock_tools.stats = Mock(return_value={"nodes": 3500, "edges": 8200})

        # query
        mock_tools.query = AsyncMock(return_value=[
            {
                "id": "func:main.rs:main",
                "name": "main",
                "entity_type": "function",
                "file_path": "src/main.rs",
                "line_start": 1,
                "line_end": 50,
                "signature": "fn main()",
            },
        ])

        # search
        mock_tools.search = AsyncMock(return_value=[
            Mock(
                file_path="src/main.rs",
                line=1,
                column=0,
                symbol="main",
                source="search",
            ),
        ])

        api = GraphAPI(mock_tools)

        # Step 1: Index
        indexed = await api.index_repository()
        assert indexed == 120

        # Step 2: Stats
        stats = api.stats()
        assert stats.nodes == 3500
        assert stats.edges == 8200
        assert stats.average_degree > 2.0

        # Step 3: Query subgraph
        nodes = await api.query(["main"], depth=2)
        assert len(nodes) == 1
        assert nodes[0].is_function

        # Step 4: Search
        results = await api.search("main function", top_k=5)
        assert len(results) == 1
        assert results[0].symbol == "main"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
