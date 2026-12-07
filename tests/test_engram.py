"""Production tests for irvin.engram module."""
import json

import pytest
from unittest.mock import AsyncMock, Mock

from irvin.engram import (
    BiologicalProperties,
    EmotionalProperties,
    Engram,
    EngramAPI,
    EngramMetadata,
    FeedbackType,
    RecallResult,
    _clamp,
)
from irvin._json import safe_json_parse, safe_json_dict
from irvin.exceptions import IrvinInternalError, IrvinValidationError


class TestSafeParseJson:
    """Tests for safe_json_parse helper function."""

    def test_parse_valid_json_string(self):
        raw = '{"id": "abc-123", "content": "test"}'
        result = safe_json_parse(raw)
        assert result == {"id": "abc-123", "content": "test"}

    def test_return_dict_unchanged(self):
        original = {"id": "abc-123"}
        result = safe_json_parse(original)
        assert result is original

    def test_invalid_json_raises_error(self):
        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_parse("not valid json {", context="engram recall")
        assert "engram recall" in str(exc_info.value)

    def test_empty_string_raises_error(self):
        with pytest.raises(IrvinInternalError):
            safe_json_parse("")

    def test_non_string_non_dict_wrapped(self):
        result = safe_json_dict(123)
        assert result == {"raw": 123}

    def test_long_json_truncated_in_error(self):
        long_json = "x" * 500
        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_parse(long_json)
        error_msg = str(exc_info.value)
        assert len(error_msg) < 400


class TestClamp:
    """Tests for _clamp helper function."""

    def test_value_within_range(self):
        assert _clamp(0.5, 0.0, 1.0) == 0.5

    def test_value_below_minimum(self):
        assert _clamp(-2.0, -1.0, 1.0) == -1.0

    def test_value_above_maximum(self):
        assert _clamp(5.0, 0.0, 1.0) == 1.0

    def test_value_at_minimum(self):
        assert _clamp(0.0, 0.0, 1.0) == 0.0

    def test_value_at_maximum(self):
        assert _clamp(1.0, 0.0, 1.0) == 1.0


class TestFeedbackType:
    """Tests for FeedbackType enum."""

    def test_all_values(self):
        assert FeedbackType.POSITIVE.value == "positive"
        assert FeedbackType.NEGATIVE.value == "negative"
        assert FeedbackType.IGNORED.value == "ignored"
        assert FeedbackType.REMEMBER.value == "remember"
        assert FeedbackType.FORGET.value == "forget"

    def test_from_string_valid(self):
        assert FeedbackType.from_string("positive") == FeedbackType.POSITIVE
        assert FeedbackType.from_string("NEGATIVE") == FeedbackType.NEGATIVE
        assert FeedbackType.from_string("  ignored  ") == FeedbackType.IGNORED
        assert FeedbackType.from_string("remember") == FeedbackType.REMEMBER
        assert FeedbackType.from_string("forget") == FeedbackType.FORGET

    def test_from_string_invalid(self):
        with pytest.raises(ValueError) as exc_info:
            FeedbackType.from_string("invalid")
        assert "Invalid feedback type" in str(exc_info.value)
        assert "invalid" in str(exc_info.value)

    def test_from_string_empty(self):
        with pytest.raises(ValueError):
            FeedbackType.from_string("")


class TestEmotionalProperties:
    """Tests for EmotionalProperties dataclass."""

    def test_default_values(self):
        props = EmotionalProperties()
        assert props.valence == 0.0
        assert props.arousal == 0.5

    def test_custom_values(self):
        props = EmotionalProperties(valence=0.8, arousal=0.3)
        assert props.valence == 0.8
        assert props.arousal == 0.3

    def test_to_dict(self):
        props = EmotionalProperties(valence=-0.5, arousal=0.9)
        result = props.to_dict()
        assert result == {"valence": -0.5, "arousal": 0.9}

    def test_from_dict(self):
        data = {"valence": 0.7, "arousal": 0.2}
        props = EmotionalProperties.from_dict(data)
        assert props.valence == 0.7
        assert props.arousal == 0.2

    def test_from_dict_missing_fields(self):
        props = EmotionalProperties.from_dict({})
        assert props.valence == 0.0
        assert props.arousal == 0.5

    def test_round_trip(self):
        original = EmotionalProperties(valence=0.6, arousal=0.4)
        data = original.to_dict()
        restored = EmotionalProperties.from_dict(data)
        assert restored.valence == original.valence
        assert restored.arousal == original.arousal


class TestBiologicalProperties:
    """Tests for BiologicalProperties dataclass."""

    def test_default_values(self):
        props = BiologicalProperties()
        assert props.importance == 0.5
        assert props.decay_rate == 0.5
        assert props.memory_type == "episodic"

    def test_custom_values(self):
        props = BiologicalProperties(
            importance=0.9, decay_rate=0.1, memory_type="semantic"
        )
        assert props.importance == 0.9
        assert props.decay_rate == 0.1
        assert props.memory_type == "semantic"

    def test_to_dict(self):
        props = BiologicalProperties(
            importance=0.7, decay_rate=0.3, memory_type="procedural"
        )
        result = props.to_dict()
        assert result == {
            "importance": 0.7,
            "decay_rate": 0.3,
            "memory_type": "procedural",
        }

    def test_from_dict(self):
        data = {
            "importance": 0.8,
            "decay_rate": 0.2,
            "memory_type": "semantic",
        }
        props = BiologicalProperties.from_dict(data)
        assert props.importance == 0.8
        assert props.decay_rate == 0.2
        assert props.memory_type == "semantic"

    def test_from_dict_missing_fields(self):
        props = BiologicalProperties.from_dict({})
        assert props.importance == 0.5
        assert props.decay_rate == 0.5
        assert props.memory_type == "episodic"


class TestEngramMetadata:
    """Tests for EngramMetadata dataclass."""

    def test_default_values(self):
        meta = EngramMetadata()
        assert meta.created_at == 0
        assert meta.last_accessed == 0
        assert meta.access_count == 0
        assert meta.tags == []

    def test_custom_values(self):
        meta = EngramMetadata(
            created_at=1000,
            last_accessed=2000,
            access_count=5,
            tags=["code", "python"],
        )
        assert meta.created_at == 1000
        assert meta.last_accessed == 2000
        assert meta.access_count == 5
        assert meta.tags == ["code", "python"]

    def test_to_dict(self):
        meta = EngramMetadata(
            created_at=1000,
            last_accessed=2000,
            access_count=3,
            tags=["test"],
        )
        result = meta.to_dict()
        assert result == {
            "created_at": 1000,
            "last_accessed": 2000,
            "access_count": 3,
            "tags": ["test"],
        }

    def test_from_dict(self):
        data = {
            "created_at": 500,
            "last_accessed": 600,
            "access_count": 2,
            "tags": ["a", "b"],
        }
        meta = EngramMetadata.from_dict(data)
        assert meta.created_at == 500
        assert meta.last_accessed == 600
        assert meta.access_count == 2
        assert meta.tags == ["a", "b"]

    def test_tags_is_independent_copy(self):
        original_tags = ["x", "y"]
        meta = EngramMetadata(tags=original_tags)
        result = meta.to_dict()
        result["tags"].append("z")
        assert "z" not in meta.tags


class TestEngram:
    """Tests for Engram dataclass."""

    def test_minimal_construction(self):
        engram = Engram(id="test-id", content="test content")
        assert engram.id == "test-id"
        assert engram.content == "test content"
        assert engram.confidence == 0.5
        assert engram.consolidated is False

    def test_full_construction(self):
        engram = Engram(
            id="eng-123",
            content="important memory",
            emotional=EmotionalProperties(valence=0.8, arousal=0.6),
            biological=BiologicalProperties(importance=0.9, decay_rate=0.1),
            metadata=EngramMetadata(
                created_at=1000,
                last_accessed=2000,
                access_count=5,
                tags=["critical"],
            ),
            confidence=0.95,
            consolidated=True,
        )
        assert engram.id == "eng-123"
        assert engram.emotional.valence == 0.8
        assert engram.biological.importance == 0.9
        assert engram.metadata.access_count == 5
        assert engram.confidence == 0.95
        assert engram.consolidated is True

    def test_to_dict(self):
        engram = Engram(
            id="test-id",
            content="test",
            emotional=EmotionalProperties(valence=0.5),
            biological=BiologicalProperties(importance=0.7),
            confidence=0.8,
        )
        result = engram.to_dict()
        assert result["id"] == "test-id"
        assert result["content"] == "test"
        assert result["emotional"]["valence"] == 0.5
        assert result["biological"]["importance"] == 0.7
        assert result["confidence"] == 0.8

    def test_from_dict_nested_format(self):
        """from_dict handles the nested dictionary format."""
        data = {
            "id": "eng-456",
            "content": "learned pattern",
            "emotional": {"valence": 0.3, "arousal": 0.7},
            "biological": {
                "importance": 0.6,
                "decay_rate": 0.4,
                "memory_type": "semantic",
            },
            "metadata": {
                "created_at": 100,
                "last_accessed": 200,
                "access_count": 3,
                "tags": ["pattern"],
            },
            "confidence": 0.85,
            "consolidated": True,
        }
        engram = Engram.from_dict(data)
        assert engram.id == "eng-456"
        assert engram.content == "learned pattern"
        assert engram.emotional.valence == 0.3
        assert engram.biological.memory_type == "semantic"
        assert engram.metadata.tags == ["pattern"]
        assert engram.confidence == 0.85
        assert engram.consolidated is True

    def test_from_dict_flat_ffi_format(self):
        """from_dict handles the flat FFI format with root-level fields."""
        data = {
            "id": "eng-789",
            "content": "ffi memory",
            "valence": 0.5,
            "arousal": 0.6,
            "importance": 0.8,
            "decay_rate": 0.3,
            "memory_type": "episodic",
            "created_at": 500,
            "last_accessed": 600,
            "access_count": 2,
            "tags": ["ffi", "test"],
            "confidence": 0.7,
            "consolidated": False,
        }
        engram = Engram.from_dict(data)
        assert engram.id == "eng-789"
        assert engram.emotional.valence == 0.5
        assert engram.emotional.arousal == 0.6
        assert engram.biological.importance == 0.8
        assert engram.biological.decay_rate == 0.3
        assert engram.metadata.tags == ["ffi", "test"]

    def test_from_dict_minimal(self):
        data = {"id": "min-id", "content": "minimal"}
        engram = Engram.from_dict(data)
        assert engram.id == "min-id"
        assert engram.emotional.valence == 0.0
        assert engram.biological.importance == 0.5
        assert engram.metadata.tags == []

    def test_round_trip(self):
        original = Engram(
            id="round-trip",
            content="test content",
            emotional=EmotionalProperties(valence=-0.3, arousal=0.8),
            biological=BiologicalProperties(
                importance=0.7, decay_rate=0.2, memory_type="procedural"
            ),
            metadata=EngramMetadata(
                created_at=500,
                last_accessed=600,
                access_count=10,
                tags=["a", "b", "c"],
            ),
            confidence=0.92,
            consolidated=True,
        )
        data = original.to_dict()
        restored = Engram.from_dict(data)
        assert restored.id == original.id
        assert restored.content == original.content
        assert restored.emotional.valence == original.emotional.valence
        assert restored.biological.memory_type == original.biological.memory_type
        assert restored.metadata.tags == original.metadata.tags
        assert restored.confidence == original.confidence
        assert restored.consolidated == original.consolidated


class TestRecallResult:
    """Tests for RecallResult dataclass."""

    def test_empty_result(self):
        result = RecallResult()
        assert result.active_memories == []
        assert result.blocked_memories == []
        assert result.total_active == 0
        assert result.total_blocked == 0

    def test_with_memories(self):
        active = [
            Engram(id="a1", content="active 1"),
            Engram(id="a2", content="active 2"),
        ]
        blocked = [Engram(id="b1", content="blocked 1")]
        result = RecallResult(active_memories=active, blocked_memories=blocked)
        assert result.total_active == 2
        assert result.total_blocked == 1

    def test_to_dict(self):
        result = RecallResult(
            active_memories=[Engram(id="a1", content="test")],
            blocked_memories=[],
        )
        data = result.to_dict()
        assert data["active_count"] == 1
        assert data["blocked_count"] == 0
        assert len(data["active_memories"]) == 1
        assert data["active_memories"][0]["id"] == "a1"

    def test_from_dict_with_active_key(self):
        """from_dict accepts the 'active' key alias from FFI."""
        data = {
            "active": [
                {"id": "a1", "content": "memory 1"},
                {"id": "a2", "content": "memory 2"},
            ],
            "blocked": [{"id": "b1", "content": "blocked"}],
        }
        result = RecallResult.from_dict(data)
        assert result.total_active == 2
        assert result.total_blocked == 1
        assert result.active_memories[0].id == "a1"

    def test_from_dict_with_active_memories_key(self):
        """from_dict accepts the 'active_memories' key."""
        data = {
            "active_memories": [{"id": "a1", "content": "test"}],
            "blocked_memories": [],
        }
        result = RecallResult.from_dict(data)
        assert result.total_active == 1
        assert result.active_memories[0].id == "a1"

    def test_from_dict_empty(self):
        result = RecallResult.from_dict({})
        assert result.total_active == 0
        assert result.total_blocked == 0

    def test_round_trip(self):
        original = RecallResult(
            active_memories=[
                Engram(
                    id="a1",
                    content="active memory",
                    emotional=EmotionalProperties(valence=0.5),
                ),
            ],
            blocked_memories=[
                Engram(id="b1", content="blocked memory"),
            ],
        )
        data = original.to_dict()
        restored = RecallResult.from_dict(data)
        assert restored.total_active == original.total_active
        assert restored.total_blocked == original.total_blocked
        assert restored.active_memories[0].id == "a1"
        assert restored.active_memories[0].emotional.valence == 0.5


class TestEngramAPI:
    """Tests for EngramAPI class."""

    @pytest.fixture
    def mock_tools(self):
        tools = Mock()
        tools.store = AsyncMock()
        tools.recall = AsyncMock()
        tools.apply_decay = AsyncMock()
        tools.apply_feedback = AsyncMock()
        return tools

    def test_init_stores_tools_reference(self, mock_tools):
        api = EngramAPI(mock_tools)
        assert api._tools is mock_tools

    # ── store ──────────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_store_basic(self, mock_tools):
        mock_tools.store.return_value = "engram-uuid-123"
        api = EngramAPI(mock_tools)
        result = await api.store("test memory")
        assert result == "engram-uuid-123"
        mock_tools.store.assert_called_once_with("test memory", 0.0, 0.5, [])

    @pytest.mark.asyncio
    async def test_store_with_all_params(self, mock_tools):
        mock_tools.store.return_value = "engram-uuid-456"
        api = EngramAPI(mock_tools)
        result = await api.store(
            "important memory",
            valence=0.8,
            importance=0.9,
            tags=["code", "python"],
        )
        assert result == "engram-uuid-456"
        mock_tools.store.assert_called_once_with(
            "important memory", 0.8, 0.9, ["code", "python"]
        )

    @pytest.mark.asyncio
    async def test_store_clamps_valence(self, mock_tools):
        mock_tools.store.return_value = "id"
        api = EngramAPI(mock_tools)
        await api.store("test", valence=5.0)
        call_args = mock_tools.store.call_args
        assert call_args[0][1] == 1.0

    @pytest.mark.asyncio
    async def test_store_clamps_negative_valence(self, mock_tools):
        mock_tools.store.return_value = "id"
        api = EngramAPI(mock_tools)
        await api.store("test", valence=-5.0)
        call_args = mock_tools.store.call_args
        assert call_args[0][1] == -1.0

    @pytest.mark.asyncio
    async def test_store_clamps_importance(self, mock_tools):
        mock_tools.store.return_value = "id"
        api = EngramAPI(mock_tools)
        await api.store("test", importance=2.0)
        call_args = mock_tools.store.call_args
        assert call_args[0][2] == 1.0

    @pytest.mark.asyncio
    async def test_store_clamps_negative_importance(self, mock_tools):
        mock_tools.store.return_value = "id"
        api = EngramAPI(mock_tools)
        await api.store("test", importance=-1.0)
        call_args = mock_tools.store.call_args
        assert call_args[0][2] == 0.0

    @pytest.mark.asyncio
    async def test_store_rejects_empty_content(self, mock_tools):
        api = EngramAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="content cannot be empty"):
            await api.store("")
        mock_tools.store.assert_not_called()

    @pytest.mark.asyncio
    async def test_store_rejects_whitespace_content(self, mock_tools):
        api = EngramAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="content cannot be empty"):
            await api.store("   ")
        mock_tools.store.assert_not_called()

    @pytest.mark.asyncio
    async def test_store_copies_tags_list(self, mock_tools):
        mock_tools.store.return_value = "id"
        api = EngramAPI(mock_tools)
        original_tags = ["a", "b"]
        await api.store("test", tags=original_tags)
        call_args = mock_tools.store.call_args
        passed_tags = call_args[0][3]
        passed_tags.append("c")
        assert "c" not in original_tags

    @pytest.mark.asyncio
    async def test_store_none_tags_becomes_empty_list(self, mock_tools):
        mock_tools.store.return_value = "id"
        api = EngramAPI(mock_tools)
        await api.store("test", tags=None)
        call_args = mock_tools.store.call_args
        assert call_args[0][3] == []

    # ── recall ─────────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_recall_basic(self, mock_tools):
        """recall() returns a RecallResult with parsed engrams."""
        mock_tools.recall.return_value = json.dumps({
            "active": [{"id": "a1", "content": "test"}],
            "blocked": [],
        })
        api = EngramAPI(mock_tools)
        result = await api.recall("search query")
        assert isinstance(result, RecallResult)
        assert result.total_active == 1
        assert result.active_memories[0].id == "a1"
        mock_tools.recall.assert_called_once_with("search query", 10, None)

    @pytest.mark.asyncio
    async def test_recall_with_top_k(self, mock_tools):
        mock_tools.recall.return_value = json.dumps({
            "active": [],
            "blocked": [],
        })
        api = EngramAPI(mock_tools)
        result = await api.recall("query", top_k=5)
        assert isinstance(result, RecallResult)
        mock_tools.recall.assert_called_once_with("query", 5, None)

    @pytest.mark.asyncio
    async def test_recall_with_emotional_context(self, mock_tools):
        mock_tools.recall.return_value = json.dumps({
            "active": [],
            "blocked": [],
        })
        api = EngramAPI(mock_tools)
        await api.recall("query", emotional_context=0.7)
        mock_tools.recall.assert_called_once_with("query", 10, 0.7)

    @pytest.mark.asyncio
    async def test_recall_passes_emotional_context_as_is(self, mock_tools):
        """recall() passes emotional_context without clamping at API level."""
        mock_tools.recall.return_value = json.dumps({
            "active": [],
            "blocked": [],
        })
        api = EngramAPI(mock_tools)
        await api.recall("query", emotional_context=5.0)
        call_args = mock_tools.recall.call_args
        assert call_args[0][2] == 5.0

    @pytest.mark.asyncio
    async def test_recall_rejects_empty_query(self, mock_tools):
        api = EngramAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="query cannot be empty"):
            await api.recall("")
        mock_tools.recall.assert_not_called()

    @pytest.mark.asyncio
    async def test_recall_rejects_zero_top_k(self, mock_tools):
        api = EngramAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.recall("query", top_k=0)
        mock_tools.recall.assert_not_called()

    @pytest.mark.asyncio
    async def test_recall_rejects_negative_top_k(self, mock_tools):
        api = EngramAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="top_k must be at least 1"):
            await api.recall("query", top_k=-5)
        mock_tools.recall.assert_not_called()

    @pytest.mark.asyncio
    async def test_recall_handles_dict_response(self, mock_tools):
        """recall() handles a dict response from the FFI layer."""
        mock_tools.recall.return_value = {
            "active": [{"id": "a1", "content": "direct"}],
            "blocked": [],
        }
        api = EngramAPI(mock_tools)
        result = await api.recall("query")
        assert isinstance(result, RecallResult)
        assert result.total_active == 1

    @pytest.mark.asyncio
    async def test_recall_handles_list_response(self, mock_tools):
        """recall() handles a plain list response from the FFI layer."""
        mock_tools.recall.return_value = [
            {"id": "a1", "content": "list item 1"},
            {"id": "a2", "content": "list item 2"},
        ]
        api = EngramAPI(mock_tools)
        result = await api.recall("query")
        assert isinstance(result, RecallResult)
        assert result.total_active == 2

    @pytest.mark.asyncio
    async def test_recall_returns_typed_engrams(self, mock_tools):
        """recall() returns RecallResult with Engram instances."""
        mock_tools.recall.return_value = json.dumps({
            "active": [
                {
                    "id": "a1",
                    "content": "memory 1",
                    "valence": 0.5,
                    "importance": 0.8,
                },
                {
                    "id": "a2",
                    "content": "memory 2",
                    "valence": -0.3,
                    "importance": 0.6,
                },
            ],
            "blocked": [
                {"id": "b1", "content": "blocked memory"},
            ],
        })
        api = EngramAPI(mock_tools)
        result = await api.recall("query", top_k=5)
        assert isinstance(result, RecallResult)
        assert result.total_active == 2
        assert result.total_blocked == 1
        assert isinstance(result.active_memories[0], Engram)
        assert result.active_memories[0].id == "a1"
        assert result.active_memories[0].emotional.valence == 0.5

    # ── apply_decay ────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_apply_decay_basic(self, mock_tools):
        mock_tools.apply_decay.return_value = 42
        api = EngramAPI(mock_tools)
        result = await api.apply_decay(0.5)
        assert result == 42
        mock_tools.apply_decay.assert_called_once_with(0.5)

    @pytest.mark.asyncio
    async def test_apply_decay_clamps_high_factor(self, mock_tools):
        mock_tools.apply_decay.return_value = 10
        api = EngramAPI(mock_tools)
        await api.apply_decay(5.0)
        call_args = mock_tools.apply_decay.call_args
        assert call_args[0][0] == 1.0

    @pytest.mark.asyncio
    async def test_apply_decay_clamps_negative_factor(self, mock_tools):
        mock_tools.apply_decay.return_value = 10
        api = EngramAPI(mock_tools)
        await api.apply_decay(-2.0)
        call_args = mock_tools.apply_decay.call_args
        assert call_args[0][0] == 0.0

    @pytest.mark.asyncio
    async def test_apply_decay_zero_factor(self, mock_tools):
        mock_tools.apply_decay.return_value = 100
        api = EngramAPI(mock_tools)
        result = await api.apply_decay(0.0)
        assert result == 100
        mock_tools.apply_decay.assert_called_once_with(0.0)

    @pytest.mark.asyncio
    async def test_apply_decay_one_factor(self, mock_tools):
        mock_tools.apply_decay.return_value = 0
        api = EngramAPI(mock_tools)
        result = await api.apply_decay(1.0)
        assert result == 0
        mock_tools.apply_decay.assert_called_once_with(1.0)

    # ── apply_feedback ─────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_apply_feedback_with_string(self, mock_tools):
        mock_tools.apply_feedback.return_value = json.dumps({
            "status": "applied",
            "id": "eng-123",
            "content": "updated memory",
            "biological": {"importance": 0.8},
        })
        api = EngramAPI(mock_tools)
        result = await api.apply_feedback("eng-123", "positive")
        assert result["id"] == "eng-123"
        mock_tools.apply_feedback.assert_called_once_with("eng-123", "positive")

    @pytest.mark.asyncio
    async def test_apply_feedback_with_enum(self, mock_tools):
        mock_tools.apply_feedback.return_value = json.dumps({
            "status": "applied",
            "id": "eng-456",
        })
        api = EngramAPI(mock_tools)
        result = await api.apply_feedback("eng-456", FeedbackType.NEGATIVE)
        assert result["id"] == "eng-456"
        mock_tools.apply_feedback.assert_called_once_with("eng-456", "negative")

    @pytest.mark.asyncio
    async def test_apply_feedback_all_types(self, mock_tools):
        mock_tools.apply_feedback.return_value = json.dumps({
            "status": "applied",
            "id": "test",
        })
        api = EngramAPI(mock_tools)
        for fb_type in FeedbackType:
            await api.apply_feedback("test-id", fb_type)
        assert mock_tools.apply_feedback.call_count == len(FeedbackType)

    @pytest.mark.asyncio
    async def test_apply_feedback_case_insensitive(self, mock_tools):
        mock_tools.apply_feedback.return_value = json.dumps({
            "status": "applied",
            "id": "test",
        })
        api = EngramAPI(mock_tools)
        await api.apply_feedback("test-id", "POSITIVE")
        mock_tools.apply_feedback.assert_called_once_with("test-id", "positive")

    @pytest.mark.asyncio
    async def test_apply_feedback_rejects_empty_id(self, mock_tools):
        api = EngramAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="engram_id cannot be empty"):
            await api.apply_feedback("", "positive")
        mock_tools.apply_feedback.assert_not_called()

    @pytest.mark.asyncio
    async def test_apply_feedback_rejects_whitespace_id(self, mock_tools):
        api = EngramAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="engram_id cannot be empty"):
            await api.apply_feedback("   ", "positive")
        mock_tools.apply_feedback.assert_not_called()

    @pytest.mark.asyncio
    async def test_apply_feedback_rejects_invalid_type(self, mock_tools):
        api = EngramAPI(mock_tools)
        with pytest.raises(ValueError, match="Invalid feedback type"):
            await api.apply_feedback("test-id", "invalid_type")
        mock_tools.apply_feedback.assert_not_called()

    @pytest.mark.asyncio
    async def test_apply_feedback_rejects_wrong_type_class(self, mock_tools):
        api = EngramAPI(mock_tools)
        with pytest.raises(IrvinInternalError, match="must be str or FeedbackType"):
            await api.apply_feedback("test-id", 123)
        mock_tools.apply_feedback.assert_not_called()

    @pytest.mark.asyncio
    async def test_apply_feedback_handles_dict_response(self, mock_tools):
        mock_tools.apply_feedback.return_value = {
            "status": "applied",
            "id": "eng-789",
            "content": "direct dict",
        }
        api = EngramAPI(mock_tools)
        result = await api.apply_feedback("eng-789", "positive")
        assert result["id"] == "eng-789"


class TestEngramAPIIntegration:
    """Integration tests for EngramAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_store_and_recall_workflow(self):
        """Test complete workflow: store an engram then recall it."""
        mock_tools = Mock()
        mock_tools.store = AsyncMock(return_value="eng-workflow-001")
        mock_tools.recall = AsyncMock(return_value=json.dumps({
            "active": [
                {
                    "id": "eng-workflow-001",
                    "content": "authentication pattern",
                    "valence": 0.5,
                    "arousal": 0.3,
                    "importance": 0.8,
                    "decay_rate": 0.2,
                    "memory_type": "episodic",
                    "tags": ["auth", "security"],
                    "created_at": 0,
                    "last_accessed": 0,
                    "access_count": 0,
                    "confidence": 0.5,
                    "consolidated": False,
                }
            ],
            "blocked": [],
        }))

        api = EngramAPI(mock_tools)

        # Store
        engram_id = await api.store(
            "authentication pattern",
            valence=0.5,
            importance=0.8,
            tags=["auth", "security"],
        )
        assert engram_id == "eng-workflow-001"

        # Recall returns RecallResult directly
        result = await api.recall("authentication")
        assert isinstance(result, RecallResult)
        assert result.total_active == 1
        assert result.active_memories[0].id == engram_id
        assert result.active_memories[0].biological.importance == 0.8

    @pytest.mark.asyncio
    async def test_decay_and_feedback_workflow(self):
        """Test workflow: apply decay then reinforce with feedback."""
        mock_tools = Mock()
        mock_tools.apply_decay = AsyncMock(return_value=15)
        mock_tools.apply_feedback = AsyncMock(return_value=json.dumps({
            "status": "applied",
            "id": "eng-reinforced",
            "biological": {"importance": 0.95, "decay_rate": 0.05},
        }))

        api = EngramAPI(mock_tools)

        # Apply decay sweep
        decayed_count = await api.apply_decay(0.3)
        assert decayed_count == 15

        # Reinforce a specific engram
        result = await api.apply_feedback("eng-reinforced", FeedbackType.POSITIVE)
        assert result["biological"]["importance"] == 0.95

    @pytest.mark.asyncio
    async def test_recall_with_emotional_context_filtering(self):
        """Test mood-congruent recall with emotional context."""
        mock_tools = Mock()
        mock_tools.recall = AsyncMock(return_value=json.dumps({
            "active": [
                {
                    "id": "pos-1",
                    "content": "happy memory",
                    "valence": 0.8,
                    "importance": 0.7,
                },
                {
                    "id": "pos-2",
                    "content": "great success",
                    "valence": 0.9,
                    "importance": 0.6,
                },
            ],
            "blocked": [
                {
                    "id": "neg-1",
                    "content": "sad event",
                    "valence": -0.7,
                    "importance": 0.5,
                },
            ],
        }))

        api = EngramAPI(mock_tools)
        result = await api.recall("events", emotional_context=0.8)

        assert result.total_active == 2
        assert result.total_blocked == 1
        # Active memories have positive valence matching the context
        for mem in result.active_memories:
            assert mem.emotional.valence > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
