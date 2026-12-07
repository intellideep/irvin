"""Production tests for the types module dataclasses and enums."""
import json
import pytest

from irvin.types import (
    CodeLocation,
    CompressionResult,
    Diagnostic,
    HealthStatus,
    HistorianEntry,
    HistorianQueryResult,
    LicenseInfo,
    LoopInfo,
    LoopStatus,
    MemoryEntry,
    MemoryPriority,
    ModelInfo,
    RiskAssessment,
    RiskTier,
    SandboxOutput,
    SearchChunk,
    SearchResult,
    Tool,
    ToolCall,
    ToolChoice,
    WebSearchConfig,
    WebSearchResult,
    _coerce_dict,
)


class TestCoerceDict:
    """Tests for the internal JSON normalization helper."""

    def test_accepts_dict_passthrough(self):
        data = {"key": "value"}
        assert _coerce_dict(data) is data

    def test_parses_json_string(self):
        raw = '{"key": "value"}'
        result = _coerce_dict(raw)
        assert result == {"key": "value"}

    def test_wraps_non_dict_parsed_value(self):
        raw = '"just a string"'
        result = _coerce_dict(raw)
        assert result == {"value": "just a string"}

    def test_wraps_arbitrary_value(self):
        result = _coerce_dict(42)
        assert result == {"value": 42}

    def test_wraps_invalid_json_string_instead_of_raising(self):
        result = _coerce_dict("{not valid json")
        assert result == {"value": "{not valid json"}


class TestMemoryPriority:
    """Tests for the MemoryPriority enum."""

    def test_values_are_lowercase_strings(self):
        assert MemoryPriority.CRITICAL.value == "critical"
        assert MemoryPriority.HIGH.value == "high"
        assert MemoryPriority.NORMAL.value == "normal"
        assert MemoryPriority.LOW.value == "low"

    def test_coerce_from_member(self):
        assert MemoryPriority.coerce(MemoryPriority.HIGH) is MemoryPriority.HIGH

    def test_coerce_from_valid_string(self):
        assert MemoryPriority.coerce("critical") is MemoryPriority.CRITICAL
        assert MemoryPriority.coerce("HIGH") is MemoryPriority.HIGH

    def test_coerce_falls_back_to_normal_for_unknown(self):
        assert MemoryPriority.coerce("unknown") is MemoryPriority.NORMAL
        assert MemoryPriority.coerce(42) is MemoryPriority.NORMAL
        assert MemoryPriority.coerce(None) is MemoryPriority.NORMAL

    def test_inherits_from_str(self):
        assert isinstance(MemoryPriority.NORMAL, str)
        assert MemoryPriority.NORMAL == "normal"


class TestLoopStatus:
    """Tests for the LoopStatus enum."""

    def test_is_terminal_flags(self):
        assert LoopStatus.COMPLETED.is_terminal
        assert LoopStatus.FAILED.is_terminal
        assert LoopStatus.CANCELLED.is_terminal
        assert not LoopStatus.IDLE.is_terminal
        assert not LoopStatus.RUNNING.is_terminal
        assert not LoopStatus.PAUSED.is_terminal

    def test_is_active_flags(self):
        assert LoopStatus.RUNNING.is_active
        assert LoopStatus.PAUSED.is_active
        assert not LoopStatus.IDLE.is_active
        assert not LoopStatus.COMPLETED.is_active


class TestCompressionResult:
    """Tests for the CompressionResult dataclass."""

    def test_from_json_with_string(self):
        raw = json.dumps({
            "original_tokens": 1000,
            "compressed_tokens": 400,
            "tokens_saved": 600,
            "compression_ratio": 0.4,
            "integrity_score": 0.92,
            "messages": [{"role": "user", "content": "hello"}],
        })
        result = CompressionResult.from_json(raw)
        assert result.original_tokens == 1000
        assert result.compressed_tokens == 400
        assert result.tokens_saved == 600
        assert result.compression_ratio == 0.4
        assert result.integrity_score == 0.92
        assert len(result.messages) == 1

    def test_from_json_with_dict(self):
        result = CompressionResult.from_json({
            "original_tokens": 500,
            "compressed_tokens": 200,
            "tokens_saved": 300,
            "compression_ratio": 0.4,
            "integrity_score": 0.85,
        })
        assert result.original_tokens == 500
        assert result.messages == []

    def test_from_json_safe_defaults(self):
        result = CompressionResult.from_json({})
        assert result.original_tokens == 0
        assert result.compression_ratio == 1.0
        assert result.integrity_score == 0.0

    def test_is_high_integrity_threshold(self):
        high = CompressionResult(100, 50, 50, 0.5, 0.85)
        low = CompressionResult(100, 50, 50, 0.5, 0.70)
        assert high.is_high_integrity
        assert not low.is_high_integrity


class TestMemoryEntry:
    """Tests for the MemoryEntry dataclass."""

    def test_from_dict_with_valid_priority(self):
        entry = MemoryEntry.from_dict({
            "id": "mem_abc",
            "content": "always use result types",
            "priority": "critical",
            "tags": ["pattern", "rust"],
            "created_at": 1700000000,
        })
        assert entry.id == "mem_abc"
        assert entry.priority is MemoryPriority.CRITICAL
        assert entry.tags == ["pattern", "rust"]

    def test_from_dict_coerces_invalid_priority_to_normal(self):
        entry = MemoryEntry.from_dict({
            "id": "mem_xyz",
            "content": "some content",
            "priority": "nonexistent_priority",
        })
        assert entry.priority is MemoryPriority.NORMAL

    def test_from_dict_rejects_non_dict(self):
        with pytest.raises(TypeError, match="expects a dict"):
            MemoryEntry.from_dict("not a dict")

    def test_from_dict_safe_defaults(self):
        entry = MemoryEntry.from_dict({})
        assert entry.id == ""
        assert entry.content == ""
        assert entry.priority is MemoryPriority.NORMAL
        assert entry.tags == []
        assert entry.created_at == 0


class TestHealthStatus:
    """Tests for the HealthStatus dataclass."""

    def test_from_json_with_string(self):
        raw = json.dumps({
            "status": "running",
            "is_operational": True,
            "graph_available": True,
            "lsp_available": False,
        })
        result = HealthStatus.from_json(raw)
        assert result.status == "running"
        assert result.is_operational is True
        assert result.graph_available is True
        assert result.lsp_available is False
        assert result.memory_available is False

    def test_from_json_with_dict(self):
        result = HealthStatus.from_json({"status": "degraded"})
        assert result.status == "degraded"
        assert result.is_operational is False

    def test_from_json_invalid_degrades_to_defaults(self):
        result = HealthStatus.from_json("{not valid")
        assert result.status == "unknown"
        assert result.is_operational is False
        assert result.graph_available is False


class TestCodeLocation:
    """Tests for the CodeLocation dataclass."""

    def test_display_format(self):
        loc = CodeLocation("src/main.rs", 42, 10, "main", "lsp")
        assert loc.display == "src/main.rs:42:10"

    def test_default_source(self):
        loc = CodeLocation("file.py", 1, 0)
        assert loc.source == "unknown"
        assert loc.symbol is None


class TestDiagnostic:
    """Tests for the Diagnostic dataclass."""

    def test_is_error_detection(self):
        error = Diagnostic(10, 0, "error", "type mismatch")
        warning = Diagnostic(10, 0, "warning", "unused variable")
        assert error.is_error
        assert not warning.is_error

    def test_is_error_case_insensitive(self):
        diag = Diagnostic(1, 0, "ERROR", "message")
        assert diag.is_error


class TestSandboxOutput:
    """Tests for the SandboxOutput dataclass."""

    def test_success_clean_exit(self):
        output = SandboxOutput(0, "ok", "", 100)
        assert output.success

    def test_success_false_on_nonzero_exit(self):
        output = SandboxOutput(1, "", "error", 100)
        assert not output.success

    def test_success_false_on_timeout(self):
        output = SandboxOutput(0, "", "", 100, timed_out=True)
        assert not output.success

    def test_success_false_on_seccomp(self):
        output = SandboxOutput(0, "", "", 100, seccomp_killed=True)
        assert not output.success

    def test_duration_secs_conversion(self):
        output = SandboxOutput(0, "", "", 1500)
        assert output.duration_secs == 1.5


class TestLoopInfo:
    """Tests for the LoopInfo dataclass."""

    def test_is_complete_with_terminal_status(self):
        info = LoopInfo("l1", "goal", LoopStatus.COMPLETED, 5, 10, 0.5)
        assert info.is_complete

    def test_is_complete_false_while_running(self):
        info = LoopInfo("l1", "goal", LoopStatus.RUNNING, 3, 10, 0.3)
        assert not info.is_complete


class TestRiskAssessment:
    """Tests for the RiskAssessment dataclass."""

    def test_is_critical(self):
        critical = RiskAssessment(95, RiskTier.CRITICAL, 50, True, True)
        low = RiskAssessment(10, RiskTier.LOW, 2, False, False)
        assert critical.is_critical
        assert not low.is_critical


class TestLicenseInfo:
    """Tests for the LicenseInfo dataclass."""

    def test_is_pro_with_valid_pro_tier(self):
        info = LicenseInfo("pro", True, "abc123")
        assert info.is_pro

    def test_is_pro_false_for_free_tier(self):
        info = LicenseInfo("free", True, "abc123")
        assert not info.is_pro

    def test_is_pro_false_for_invalid_license(self):
        info = LicenseInfo("pro", False, "abc123")
        assert not info.is_pro

    def test_has_feature_case_insensitive(self):
        info = LicenseInfo("pro", True, "fp", features=["Graph", "Skills"])
        assert info.has_feature("graph")
        assert info.has_feature("SKILLS")
        assert not info.has_feature("telemetry")


class TestSearchChunk:
    """Tests for the SearchChunk dataclass."""

    def test_from_dict(self):
        chunk = SearchChunk.from_dict({
            "content": "def hello(): pass",
            "file_path": "src/main.py",
            "start_line": 10,
            "end_line": 11,
            "symbol": "hello",
            "chunk_type": "function",
        })
        assert chunk.content == "def hello(): pass"
        assert chunk.symbol == "hello"

    def test_from_dict_safe_defaults(self):
        chunk = SearchChunk.from_dict({})
        assert chunk.content == ""
        assert chunk.start_line == 0
        assert chunk.symbol is None

    def test_from_dict_rejects_non_dict(self):
        with pytest.raises(TypeError):
            SearchChunk.from_dict("not a dict")


class TestSearchResult:
    """Tests for the SearchResult dataclass."""

    def test_from_dict_constructs_nested_chunk(self):
        result = SearchResult.from_dict({
            "chunk": {
                "content": "code",
                "file_path": "a.py",
                "start_line": 1,
                "end_line": 2,
            },
            "score": 0.85,
            "bm25_score": 0.7,
            "vector_score": 0.9,
            "formatted_context": "context",
        })
        assert isinstance(result.chunk, SearchChunk)
        assert result.chunk.file_path == "a.py"
        assert result.score == 0.85

    def test_from_dict_accepts_pre_built_chunk(self):
        chunk = SearchChunk("code", "a.py", 1, 2)
        result = SearchResult.from_dict({"chunk": chunk, "score": 0.5})
        assert result.chunk is chunk


class TestHistorianEntry:
    """Tests for the HistorianEntry dataclass."""

    def test_from_dict_full(self):
        entry = HistorianEntry.from_dict({
            "commit_hash": "abc123",
            "timestamp": 1700000000,
            "author": "alice",
            "message": "fix auth bug",
            "symbols_changed": ["login", "validate_token"],
            "files_changed": ["src/auth.py"],
            "narrative": "Fixed authentication",
        })
        assert entry.commit_hash == "abc123"
        assert entry.symbols_changed == ["login", "validate_token"]

    def test_from_dict_safe_defaults(self):
        entry = HistorianEntry.from_dict({})
        assert entry.commit_hash == ""
        assert entry.timestamp == 0
        assert entry.symbols_changed == []


class TestHistorianQueryResult:
    """Tests for the HistorianQueryResult dataclass."""

    def test_from_dict_builds_entries(self):
        result = HistorianQueryResult.from_dict({
            "query": "auth",
            "narrative": "The auth module evolved...",
            "entries": [
                {"commit_hash": "a", "timestamp": 1, "author": "x", "message": "m1"},
                {"commit_hash": "b", "timestamp": 2, "author": "y", "message": "m2"},
            ],
            "count": 2,
        })
        assert len(result.entries) == 2
        assert isinstance(result.entries[0], HistorianEntry)
        assert result.count == 2

    def test_count_defaults_to_entries_length(self):
        result = HistorianQueryResult.from_dict({
            "query": "q",
            "narrative": "n",
            "entries": [{"commit_hash": "a", "timestamp": 1, "author": "x", "message": "m"}],
        })
        assert result.count == 1

    def test_build_narrative_backward_compatible(self):
        result = HistorianQueryResult("q", "the narrative", [], 0)
        assert result.build_narrative() == "the narrative"
        assert result.build_narrative() == result.narrative


class TestModelInfo:
    """Tests for the ModelInfo dataclass."""

    def test_from_dict_full(self):
        info = ModelInfo.from_dict({
            "id": "claude-3-opus",
            "name": "Claude 3 Opus",
            "max_context": 200000,
            "max_output": 4096,
            "supports_tools": True,
            "supports_streaming": True,
            "supports_vision": True,
            "supports_web_search": False,
            "input_cost_per_1m": 15.0,
            "output_cost_per_1m": 75.0,
            "cache_read_cost_per_1m": 1.5,
            "knowledge_cutoff": "2024-04",
        })
        assert info.id == "claude-3-opus"
        assert info.max_context == 200000
        assert info.cache_read_cost_per_1m == 1.5

    def test_supports_cache_detection(self):
        with_cache = ModelInfo.from_dict({
            "id": "m1", "name": "m1", "max_context": 1, "max_output": 1,
            "supports_tools": False, "supports_streaming": False,
            "supports_vision": False, "supports_web_search": False,
            "input_cost_per_1m": 0, "output_cost_per_1m": 0,
            "cache_read_cost_per_1m": 0.5,
        })
        without_cache = ModelInfo.from_dict({
            "id": "m2", "name": "m2", "max_context": 1, "max_output": 1,
            "supports_tools": False, "supports_streaming": False,
            "supports_vision": False, "supports_web_search": False,
            "input_cost_per_1m": 0, "output_cost_per_1m": 0,
        })
        assert with_cache.supports_cache
        assert not without_cache.supports_cache


class TestToolCall:
    """Tests for the ToolCall dataclass."""

    def test_parse_arguments_valid_json(self):
        call = ToolCall("c1", "search", '{"query": "hello", "limit": 5}')
        args = call.parse_arguments()
        assert args == {"query": "hello", "limit": 5}

    def test_parse_arguments_empty_string(self):
        call = ToolCall("c1", "noop", "")
        assert call.parse_arguments() == {}

    def test_parse_arguments_invalid_json(self):
        call = ToolCall("c1", "broken", "{not json")
        with pytest.raises(ValueError, match="invalid JSON"):
            call.parse_arguments()

    def test_parse_arguments_non_dict_raises(self):
        call = ToolCall("c1", "list", "[1, 2, 3]")
        with pytest.raises(ValueError, match="must decode to a dict"):
            call.parse_arguments()


class TestTool:
    """Tests for the Tool dataclass."""

    def test_to_json_serializes_parameters(self):
        tool = Tool("search", "Search the web", {"type": "object"})
        assert tool.to_json() == '{"type": "object"}'


class TestToolChoice:
    """Tests for the ToolChoice enum."""

    def test_values_match_legacy_strings(self):
        assert ToolChoice.AUTO == "auto"
        assert ToolChoice.NONE == "none"

    def test_required_returns_tool_name(self):
        assert ToolChoice.required("get_weather") == "get_weather"

    def test_required_rejects_empty_name(self):
        with pytest.raises(ValueError, match="cannot be empty"):
            ToolChoice.required("")
        with pytest.raises(ValueError, match="cannot be empty"):
            ToolChoice.required("   ")

    def test_is_str_subclass(self):
        assert isinstance(ToolChoice.AUTO, str)


class TestWebSearchTypes:
    """Tests for the web search dataclasses."""

    def test_web_search_config_defaults(self):
        config = WebSearchConfig()
        assert config.enabled is True
        assert config.max_results is None
        assert config.sources is None
        assert config.location is None

    def test_web_search_result_defaults(self):
        result = WebSearchResult(query="rust async")
        assert result.query == "rust async"
        assert result.results == []
        assert result.citations == []
        assert result.total_results == 0


class TestBackwardCompatibility:
    """Tests ensuring the module level re-export of SwarmReport still works."""

    def test_swarm_report_accessible_via_getattr(self):
        import irvin.types as types_module
        from irvin.agent import SwarmReport
        assert types_module.SwarmReport is SwarmReport

    def test_swarm_report_in_all(self):
        from irvin.types import __all__
        assert "SwarmReport" in __all__

    def test_unknown_attribute_raises(self):
        import irvin.types as types_module
        with pytest.raises(AttributeError, match="no attribute"):
            _ = types_module.NonexistentType
