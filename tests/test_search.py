"""Production tests for irvin.search module."""
import pytest
from unittest.mock import AsyncMock, Mock
from irvin.search import (
    IndexStats,
    SearchAPI,
    _normalize_search_result,
)
from irvin.exceptions import IrvinValidationError
from irvin.types import SearchChunk, SearchResult


class TestNormalizeSearchResult:
    """Tests for _normalize_search_result helper function."""

    def test_passthrough_search_result(self):
        """SearchResult instances are returned unchanged."""
        original = SearchResult(
            chunk=SearchChunk(
                content="fn main() {}",
                file_path="src/main.rs",
                start_line=1,
                end_line=3,
                symbol="main",
                chunk_type="function",
            ),
            score=0.95,
            bm25_score=0.8,
            vector_score=0.9,
            formatted_context="fn main() {}",
        )
        result = _normalize_search_result(original)
        assert result is original

    def test_from_dict(self):
        """Dictionary input is converted via SearchResult.from_dict."""
        data = {
            "chunk": {
                "content": "class Auth:",
                "file_path": "src/auth.py",
                "start_line": 10,
                "end_line": 50,
                "symbol": "Auth",
                "chunk_type": "class",
            },
            "score": 0.85,
            "bm25_score": 0.7,
            "vector_score": 0.8,
            "formatted_context": "class Auth: ...",
        }
        result = _normalize_search_result(data)
        assert isinstance(result, SearchResult)
        assert result.score == 0.85
        assert result.chunk.file_path == "src/auth.py"
        assert result.chunk.symbol == "Auth"

    def test_from_pyobject_with_attributes(self):
        """PyO3 objects with attributes are converted correctly."""
        mock_chunk = Mock()
        mock_chunk.content = "def process():"
        mock_chunk.file_path = "src/engine.py"
        mock_chunk.start_line = 20
        mock_chunk.end_line = 40
        mock_chunk.symbol = "process"
        mock_chunk.chunk_type = "function"
        mock_result = Mock()
        mock_result.chunk = mock_chunk
        mock_result.score = 0.92
        mock_result.bm25_score = 0.85
        mock_result.vector_score = 0.88
        mock_result.formatted_context = "def process(): ..."
        result = _normalize_search_result(mock_result)
        assert isinstance(result, SearchResult)
        assert result.score == 0.92
        assert result.bm25_score == 0.85
        assert result.vector_score == 0.88
        assert result.chunk.content == "def process():"
        assert result.chunk.file_path == "src/engine.py"
        assert result.chunk.start_line == 20
        assert result.chunk.symbol == "process"

    def test_from_pyobject_with_dict_chunk(self):
        """PyO3 objects with dict chunks are handled."""
        mock_result = Mock()
        mock_result.chunk = {
            "content": "test content",
            "file_path": "test.rs",
            "start_line": 1,
            "end_line": 5,
            "symbol": "test",
            "chunk_type": "function",
        }
        mock_result.score = 0.75
        mock_result.bm25_score = 0.6
        mock_result.vector_score = 0.7
        mock_result.formatted_context = "test"
        result = _normalize_search_result(mock_result)
        assert isinstance(result, SearchResult)
        assert result.chunk.content == "test content"

    def test_from_pyobject_with_search_chunk(self):
        """PyO3 objects with SearchChunk instances are preserved."""
        chunk = SearchChunk(
            content="existing chunk",
            file_path="src/lib.rs",
            start_line=5,
            end_line=15,
            symbol="helper",
            chunk_type="function",
        )
        mock_result = Mock()
        mock_result.chunk = chunk
        mock_result.score = 0.88
        mock_result.bm25_score = 0.8
        mock_result.vector_score = 0.85
        mock_result.formatted_context = "helper"
        result = _normalize_search_result(mock_result)
        assert result.chunk is chunk

    def test_from_flat_pyobject_without_chunk(self):
        """Flat PyO3 objects without chunk attribute use fallback."""
        mock_result = Mock(spec=[])
        mock_result.content = "flat content"
        mock_result.file_path = "flat.rs"
        mock_result.start_line = 1
        mock_result.end_line = 10
        mock_result.symbol = "flat_func"
        mock_result.chunk_type = "function"
        mock_result.score = 0.5
        mock_result.bm25_score = 0.4
        mock_result.vector_score = 0.45
        mock_result.formatted_context = "flat"
        result = _normalize_search_result(mock_result)
        assert isinstance(result, SearchResult)
        assert result.chunk.content == "flat content"
        assert result.chunk.file_path == "flat.rs"
        assert result.score == 0.5

    def test_missing_attributes_default_to_zero(self):
        """Missing attributes on PyO3 objects default to safe values."""
        mock_result = Mock(spec=["score"])
        mock_result.score = 0.3
        result = _normalize_search_result(mock_result)
        assert result.score == 0.3
        assert result.bm25_score == 0.0
        assert result.vector_score == 0.0
        assert result.chunk.content == ""
        assert result.chunk.file_path == ""


class TestIndexStats:
    """Tests for IndexStats dataclass."""

    def test_default_values(self):
        stats = IndexStats()
        assert stats.chunks_indexed == 0
        assert stats.files_indexed == 0
        assert stats.build_time_ms == 0

    def test_custom_values(self):
        stats = IndexStats(chunks_indexed=1500, files_indexed=42, build_time_ms=3500)
        assert stats.chunks_indexed == 1500
        assert stats.files_indexed == 42
        assert stats.build_time_ms == 3500

    def test_from_dict(self):
        data = {"chunks_indexed": 800, "files_indexed": 25, "build_time_ms": 1200}
        stats = IndexStats.from_dict(data)
        assert stats.chunks_indexed == 800
        assert stats.files_indexed == 25
        assert stats.build_time_ms == 1200

    def test_from_dict_missing_fields(self):
        stats = IndexStats.from_dict({})
        assert stats.chunks_indexed == 0
        assert stats.files_indexed == 0
        assert stats.build_time_ms == 0

    def test_to_dict_round_trip(self):
        original = IndexStats(chunks_indexed=500, files_indexed=15, build_time_ms=2000)
        data = original.to_dict()
        restored = IndexStats.from_dict(data)
        assert restored.chunks_indexed == original.chunks_indexed
        assert restored.files_indexed == original.files_indexed
        assert restored.build_time_ms == original.build_time_ms


class TestSearchAPI:
    """Tests for SearchAPI class."""

    @pytest.fixture
    def mock_tools(self):
        tools = Mock()
        tools.hybrid_search = AsyncMock()
        tools.index_file = AsyncMock()
        tools.indexed_chunks_count = Mock()
        tools.indexed_symbols_count = Mock()
        tools.rebuild_index = AsyncMock()
        return tools

    def test_init_stores_tools_reference(self, mock_tools):
        api = SearchAPI(mock_tools)
        assert api._search is mock_tools

    @pytest.mark.asyncio
    async def test_hybrid_search_basic(self, mock_tools):
        mock_result = Mock()
        mock_result.chunk = Mock()
        mock_result.chunk.content = "fn main() {}"
        mock_result.chunk.file_path = "src/main.rs"
        mock_result.chunk.start_line = 1
        mock_result.chunk.end_line = 3
        mock_result.chunk.symbol = "main"
        mock_result.chunk.chunk_type = "function"
        mock_result.score = 0.95
        mock_result.bm25_score = 0.8
        mock_result.vector_score = 0.9
        mock_result.formatted_context = "fn main() {}"
        mock_tools.hybrid_search.return_value = [mock_result]
        api = SearchAPI(mock_tools)
        results = await api.hybrid_search("main function")
        assert len(results) == 1
        assert isinstance(results[0], SearchResult)
        assert results[0].score == 0.95
        assert results[0].chunk.file_path == "src/main.rs"
        mock_tools.hybrid_search.assert_called_once_with("main function", 10, 0.5, 2, None)

    @pytest.mark.asyncio
    async def test_hybrid_search_with_all_params(self, mock_tools):
        mock_tools.hybrid_search.return_value = []
        api = SearchAPI(mock_tools)
        await api.hybrid_search("auth module", top_k=20, alpha=0.8, depth=3, type_filter="class")
        mock_tools.hybrid_search.assert_called_once_with("auth module", 20, 0.8, 3, "class")

    @pytest.mark.asyncio
    async def test_hybrid_search_empty_query_raises_error(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.hybrid_search("")
        mock_tools.hybrid_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_hybrid_search_whitespace_query_raises_error(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.hybrid_search("   ")
        mock_tools.hybrid_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_hybrid_search_zero_top_k_raises_error(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.hybrid_search("test", top_k=0)
        mock_tools.hybrid_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_hybrid_search_negative_top_k_raises_error(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.hybrid_search("test", top_k=-5)
        mock_tools.hybrid_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_hybrid_search_alpha_below_zero_raises_error(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="alpha must be between"):
            await api.hybrid_search("test", alpha=-0.1)
        mock_tools.hybrid_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_hybrid_search_alpha_above_one_raises_error(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="alpha must be between"):
            await api.hybrid_search("test", alpha=1.5)
        mock_tools.hybrid_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_hybrid_search_alpha_boundary_values(self, mock_tools):
        mock_tools.hybrid_search.return_value = []
        api = SearchAPI(mock_tools)
        await api.hybrid_search("test", alpha=0.0)
        await api.hybrid_search("test", alpha=1.0)
        assert mock_tools.hybrid_search.call_count == 2

    @pytest.mark.asyncio
    async def test_hybrid_search_negative_depth_raises_error(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="depth cannot be negative"):
            await api.hybrid_search("test", depth=-1)
        mock_tools.hybrid_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_hybrid_search_zero_depth_allowed(self, mock_tools):
        mock_tools.hybrid_search.return_value = []
        api = SearchAPI(mock_tools)
        await api.hybrid_search("test", depth=0)
        mock_tools.hybrid_search.assert_called_once()

    @pytest.mark.asyncio
    async def test_hybrid_search_empty_results(self, mock_tools):
        mock_tools.hybrid_search.return_value = []
        api = SearchAPI(mock_tools)
        results = await api.hybrid_search("nonexistent symbol")
        assert results == []

    @pytest.mark.asyncio
    async def test_hybrid_search_returns_search_results(self, mock_tools):
        mock_result = Mock()
        mock_result.chunk = Mock()
        mock_result.chunk.content = "test content"
        mock_result.chunk.file_path = "test.rs"
        mock_result.chunk.start_line = 1
        mock_result.chunk.end_line = 5
        mock_result.chunk.symbol = "test_func"
        mock_result.chunk.chunk_type = "function"
        mock_result.score = 0.88
        mock_result.bm25_score = 0.75
        mock_result.vector_score = 0.82
        mock_result.formatted_context = "test"
        mock_tools.hybrid_search.return_value = [mock_result]
        api = SearchAPI(mock_tools)
        results = await api.hybrid_search("test")
        assert len(results) == 1
        assert isinstance(results[0], SearchResult)
        assert results[0].score == 0.88
        assert results[0].chunk.symbol == "test_func"

    @pytest.mark.asyncio
    async def test_hybrid_search_validates_params(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.hybrid_search("")
        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.hybrid_search("test", top_k=0)
        with pytest.raises(IrvinValidationError, match="alpha must be between"):
            await api.hybrid_search("test", alpha=2.0)
        with pytest.raises(IrvinValidationError, match="depth cannot be negative"):
            await api.hybrid_search("test", depth=-1)
        mock_tools.hybrid_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_index_file_success(self, mock_tools):
        mock_tools.index_file.return_value = 15
        api = SearchAPI(mock_tools)
        result = await api.index_file("src/main.rs")
        assert result == 15
        mock_tools.index_file.assert_called_once_with("src/main.rs")

    @pytest.mark.asyncio
    async def test_index_file_empty_path_raises_error(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.index_file("")
        mock_tools.index_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_index_file_whitespace_path_raises_error(self, mock_tools):
        api = SearchAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.index_file("   ")
        mock_tools.index_file.assert_not_called()

    def test_indexed_chunks_count(self, mock_tools):
        mock_tools.indexed_chunks_count.return_value = 1250
        api = SearchAPI(mock_tools)
        result = api.indexed_chunks_count()
        assert result == 1250
        mock_tools.indexed_chunks_count.assert_called_once()

    def test_indexed_chunks_count_zero(self, mock_tools):
        mock_tools.indexed_chunks_count.return_value = 0
        api = SearchAPI(mock_tools)
        result = api.indexed_chunks_count()
        assert result == 0

    def test_indexed_symbols_count(self, mock_tools):
        mock_tools.indexed_symbols_count.return_value = 350
        api = SearchAPI(mock_tools)
        result = api.indexed_symbols_count()
        assert result == 350
        mock_tools.indexed_symbols_count.assert_called_once()

    def test_indexed_symbols_count_zero(self, mock_tools):
        mock_tools.indexed_symbols_count.return_value = 0
        api = SearchAPI(mock_tools)
        result = api.indexed_symbols_count()
        assert result == 0

    @pytest.mark.asyncio
    async def test_rebuild_index_returns_index_stats(self, mock_tools):
        mock_tools.rebuild_index.return_value = {
            "chunks_indexed": 2000,
            "files_indexed": 50,
            "build_time_ms": 5000,
        }
        api = SearchAPI(mock_tools)
        result = await api.rebuild_index()
        assert isinstance(result, IndexStats)
        assert result.chunks_indexed == 2000
        assert result.files_indexed == 50
        assert result.build_time_ms == 5000
        mock_tools.rebuild_index.assert_called_once()

    @pytest.mark.asyncio
    async def test_rebuild_index_int_response(self, mock_tools):
        mock_tools.rebuild_index.return_value = 1500
        api = SearchAPI(mock_tools)
        result = await api.rebuild_index()
        assert isinstance(result, IndexStats)
        assert result.chunks_indexed == 1500
        assert result.files_indexed == 0
        assert result.build_time_ms == 0


class TestSearchAPIIntegration:
    """Integration tests for SearchAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_full_search_workflow(self):
        mock_tools = Mock()
        mock_tools.indexed_chunks_count = Mock(return_value=500)

        mock_result1 = Mock()
        mock_result1.chunk = Mock()
        mock_result1.chunk.content = "fn authenticate(user: &User) -> Result<Token>"
        mock_result1.chunk.file_path = "src/auth.rs"
        mock_result1.chunk.start_line = 25
        mock_result1.chunk.end_line = 45
        mock_result1.chunk.symbol = "authenticate"
        mock_result1.chunk.chunk_type = "function"
        mock_result1.score = 0.92
        mock_result1.bm25_score = 0.85
        mock_result1.vector_score = 0.88
        mock_result1.formatted_context = "fn authenticate(user: &User) -> Result<Token> { ... }"

        mock_result2 = Mock()
        mock_result2.chunk = Mock()
        mock_result2.chunk.content = "struct AuthConfig { ... }"
        mock_result2.chunk.file_path = "src/auth.rs"
        mock_result2.chunk.start_line = 10
        mock_result2.chunk.end_line = 20
        mock_result2.chunk.symbol = "AuthConfig"
        mock_result2.chunk.chunk_type = "class"
        mock_result2.score = 0.78
        mock_result2.bm25_score = 0.7
        mock_result2.vector_score = 0.75
        mock_result2.formatted_context = "struct AuthConfig { ... }"

        mock_tools.hybrid_search = AsyncMock(return_value=[mock_result1, mock_result2])
        mock_tools.index_file = AsyncMock(return_value=8)

        api = SearchAPI(mock_tools)

        assert api.indexed_chunks_count() == 500

        results = await api.hybrid_search("authentication")
        assert len(results) == 2
        assert isinstance(results[0], SearchResult)
        assert results[0].score == 0.92
        assert results[0].chunk.symbol == "authenticate"
        assert results[1].score == 0.78
        assert results[1].chunk.symbol == "AuthConfig"

        chunks = await api.index_file("src/auth.rs")
        assert chunks == 8

    @pytest.mark.asyncio
    async def test_rebuild_and_verify_workflow(self):
        mock_tools = Mock()
        mock_tools.rebuild_index = AsyncMock(return_value={
            "chunks_indexed": 2500,
            "files_indexed": 75,
            "build_time_ms": 8000,
        })
        mock_tools.indexed_chunks_count = Mock(return_value=2500)
        mock_tools.indexed_symbols_count = Mock(return_value=800)

        api = SearchAPI(mock_tools)

        stats = await api.rebuild_index()
        assert isinstance(stats, IndexStats)
        assert stats.chunks_indexed == 2500
        assert stats.files_indexed == 75
        assert stats.build_time_ms == 8000

        assert api.indexed_chunks_count() == 2500
        assert api.indexed_symbols_count() == 800

    @pytest.mark.asyncio
    async def test_search_with_type_filter(self):
        mock_tools = Mock()
        mock_result = Mock()
        mock_result.chunk = Mock()
        mock_result.chunk.content = "class DatabaseConnection:"
        mock_result.chunk.file_path = "src/db.py"
        mock_result.chunk.start_line = 5
        mock_result.chunk.end_line = 50
        mock_result.chunk.symbol = "DatabaseConnection"
        mock_result.chunk.chunk_type = "class"
        mock_result.score = 0.95
        mock_result.bm25_score = 0.9
        mock_result.vector_score = 0.92
        mock_result.formatted_context = "class DatabaseConnection: ..."
        mock_tools.hybrid_search = AsyncMock(return_value=[mock_result])

        api = SearchAPI(mock_tools)
        results = await api.hybrid_search("database connection", type_filter="class")
        assert len(results) == 1
        assert isinstance(results[0], SearchResult)
        assert results[0].chunk.chunk_type == "class"
        assert results[0].chunk.symbol == "DatabaseConnection"
        mock_tools.hybrid_search.assert_called_once_with(
            "database connection", 10, 0.5, 2, "class"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
