"""Engram API for biological memory with emotional valence and decay.

The engram system models biological memory using Ebbinghaus decay curves,
emotional valence weighting, and automatic consolidation from episodic
to semantic memory. Memories are stored with importance scores that
determine retention strength and decay rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Union

from ._json import safe_json_parse
from .exceptions import IrvinInternalError, IrvinValidationError


class FeedbackType(str, Enum):
    """Feedback signal types for engram reinforcement learning.

    Each signal modulates the biological properties of an engram differently:

    - POSITIVE: Increases importance and reduces decay rate, reinforcing retention.
    - NEGATIVE: Decreases importance and accelerates decay, weakening the memory.
    - IGNORED: Slightly increases decay without changing importance.
    - REMEMBER: Marks the engram as permanent with maximum importance and zero decay.
    - FORGET: Marks the engram for pruning with minimum importance and maximum decay.
    """

    POSITIVE = "positive"
    NEGATIVE = "negative"
    IGNORED = "ignored"
    REMEMBER = "remember"
    FORGET = "forget"

    @classmethod
    def from_string(cls, value: str) -> FeedbackType:
        """Convert a string to a FeedbackType enum member.

        The comparison is case-insensitive and strips surrounding whitespace.
        Raises ValueError with the list of valid types when the input does
        not match any known member.
        """
        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        valid = ", ".join(f'"{m.value}"' for m in cls)
        raise ValueError(
            f"Invalid feedback type: '{value}'. Valid types: {valid}"
        )


@dataclass
class EmotionalProperties:
    """Emotional properties attached to an engram.

    Valence represents the emotional tone on a continuous scale from -1.0
    (very negative) to +1.0 (very positive). A neutral memory has valence
    close to 0.0. Valence influences mood-congruent recall: when an
    emotional_context is provided during recall, engrams whose valence is
    within 0.5 of the context value are prioritized.

    Arousal represents the intensity of the emotional response from 0.0
    (calm, low activation) to 1.0 (highly activated, intense). High-arousal
    memories tend to be more resistant to decay.
    """

    valence: float = 0.0
    arousal: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {"valence": self.valence, "arousal": self.arousal}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmotionalProperties:
        """Construct from dictionary with safe defaults for missing fields."""
        return cls(
            valence=data.get("valence", 0.0),
            arousal=data.get("arousal", 0.5),
        )


@dataclass
class BiologicalProperties:
    """Biological memory properties controlling retention and decay.

    Importance ranges from 0.0 (forgettable) to 1.0 (critical). It acts as
    the primary ranking signal during recall and determines how quickly the
    memory resists decay. Higher importance memories survive longer under
    Ebbinghaus decay sweeps.

    The decay_rate controls how aggressively the memory fades over time.
    A rate of 0.0 means the memory never decays (permanent). A rate of 1.0
    means maximum decay per sweep cycle. Feedback signals modulate this
    rate: positive feedback reduces it, negative feedback increases it.

    Memory type determines consolidation behavior. Episodic memories are
    specific events that can be clustered and promoted into semantic memories
    during consolidation cycles. Semantic memories are abstracted patterns
    that are protected from decay. Procedural memories represent learned
    skills and have the lowest base decay rate.
    """

    importance: float = 0.5
    decay_rate: float = 0.5
    memory_type: str = "episodic"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "importance": self.importance,
            "decay_rate": self.decay_rate,
            "memory_type": self.memory_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BiologicalProperties:
        """Construct from dictionary with safe defaults for missing fields."""
        return cls(
            importance=data.get("importance", 0.5),
            decay_rate=data.get("decay_rate", 0.5),
            memory_type=data.get("memory_type", "episodic"),
        )


@dataclass
class EngramMetadata:
    """Metadata associated with an engram including timestamps and tags.

    Tracks creation time, last access time, and access count for
    frequency-based reinforcement. Memories that are accessed frequently
    receive a retention boost during consolidation cycles.

    Context tags provide categorical labels for filtering and grouping
    during recall operations. Tags are also used by the consolidation
    engine to cluster related episodic memories before promoting them
    into semantic summaries.
    """

    created_at: int = 0
    last_accessed: int = 0
    access_count: int = 0
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EngramMetadata:
        """Construct from dictionary with safe defaults for missing fields."""
        return cls(
            created_at=data.get("created_at", 0),
            last_accessed=data.get("last_accessed", 0),
            access_count=data.get("access_count", 0),
            tags=data.get("tags", []),
        )


@dataclass
class Engram:
    """A biological memory unit with emotional and retention properties.

    Each engram contains text content, an embedding vector for semantic
    similarity search, emotional properties for valence-based filtering,
    biological properties controlling decay and importance, and metadata
    for tracking access patterns.

    The Engram dataclass uses a nested structure where emotional, biological,
    and metadata properties are grouped into their own sub-objects. This
    differs from the flat format returned by the Rust FFI, which places all
    fields at the root level. The ``from_dict`` classmethod handles both
    formats transparently by detecting the presence of flat keys like
    ``valence`` or ``importance`` at the root level.

    Use `.to_dict()` on any result if you need the raw dictionary form.
    """

    id: str
    content: str
    emotional: EmotionalProperties = field(default_factory=EmotionalProperties)
    biological: BiologicalProperties = field(default_factory=BiologicalProperties)
    metadata: EngramMetadata = field(default_factory=EngramMetadata)
    confidence: float = 0.5
    consolidated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization using nested structure."""
        return {
            "id": self.id,
            "content": self.content,
            "emotional": self.emotional.to_dict(),
            "biological": self.biological.to_dict(),
            "metadata": self.metadata.to_dict(),
            "confidence": self.confidence,
            "consolidated": self.consolidated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Engram:
        """Construct Engram from either flat FFI format or nested format.

        When the dictionary contains flat keys like ``valence``, ``importance``,
        or ``tags`` at the root level, it is treated as FFI output and the
        fields are mapped into the nested sub-objects. Otherwise, the
        dictionary is expected to already use the nested structure with
        ``emotional``, ``biological``, and ``metadata`` sub-dictionaries.
        """
        if "valence" in data or "importance" in data or "tags" in data:
            emotional = EmotionalProperties(
                valence=data.get("valence", 0.0),
                arousal=data.get("arousal", 0.5),
            )
            biological = BiologicalProperties(
                importance=data.get("importance", 0.5),
                decay_rate=data.get("decay_rate", 0.5),
                memory_type=data.get("memory_type", "episodic"),
            )
            metadata = EngramMetadata(
                created_at=data.get("created_at", 0),
                last_accessed=data.get("last_accessed", 0),
                access_count=data.get("access_count", 0),
                tags=data.get("tags", []),
            )
            return cls(
                id=data.get("id", ""),
                content=data.get("content", ""),
                emotional=emotional,
                biological=biological,
                metadata=metadata,
                confidence=data.get("confidence", 0.5),
                consolidated=data.get("consolidated", False),
            )

        return cls(
            id=data.get("id", ""),
            content=data.get("content", ""),
            emotional=EmotionalProperties.from_dict(data.get("emotional", {})),
            biological=BiologicalProperties.from_dict(data.get("biological", {})),
            metadata=EngramMetadata.from_dict(data.get("metadata", {})),
            confidence=data.get("confidence", 0.5),
            consolidated=data.get("consolidated", False),
        )


@dataclass
class RecallResult:
    """Result from an engram recall operation.

    Contains the list of active memories that matched the query and were
    above the importance and confidence thresholds, plus any blocked
    memories that were considered but filtered out by the retrieval
    pipeline.

    Active memories are ranked by a composite score combining importance,
    cosine similarity to the query embedding, tag and symbol match bonuses,
    and emotional context alignments. Blocked memories fell below the
    minimum importance threshold, exceeded the maximum age limit, or were
    filtered by emotional context mismatch.

    Use `.to_dict()` on the result if you need the raw dictionary form.
    """

    active_memories: list[Engram] = field(default_factory=list)
    blocked_memories: list[Engram] = field(default_factory=list)

    @property
    def total_active(self) -> int:
        """Number of active memories returned."""
        return len(self.active_memories)

    @property
    def total_blocked(self) -> int:
        """Number of blocked memories filtered out."""
        return len(self.blocked_memories)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "active_memories": [e.to_dict() for e in self.active_memories],
            "blocked_memories": [e.to_dict() for e in self.blocked_memories],
            "active_count": self.total_active,
            "blocked_count": self.total_blocked,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecallResult:
        """Construct RecallResult from dictionary.

        Accepts both ``active_memories`` / ``blocked_memories`` keys and
        the shorter ``active`` / ``blocked`` aliases used by the FFI layer.
        """
        active = [
            Engram.from_dict(e)
            for e in data.get("active_memories", data.get("active", []))
        ]
        blocked = [
            Engram.from_dict(e)
            for e in data.get("blocked_memories", data.get("blocked", []))
        ]
        return cls(active_memories=active, blocked_memories=blocked)


def _clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a numeric value to the specified range."""
    return max(min_val, min(max_val, value))


def _engram_from_flat_dict(d: dict[str, Any]) -> Engram:
    """Build an Engram from the flat dictionary format returned by the Rust FFI.

    Fields handled:
        id, content, valence, arousal, importance, decay_rate, memory_type,
        created_at, last_accessed, access_count, tags, confidence, consolidated.
    """
    return Engram(
        id=str(d.get("id", "")),
        content=str(d.get("content", "")),
        emotional=EmotionalProperties(
            valence=float(d.get("valence", 0.0)),
            arousal=float(d.get("arousal", 0.5)),
        ),
        biological=BiologicalProperties(
            importance=float(d.get("importance", 0.5)),
            decay_rate=float(d.get("decay_rate", 0.5)),
            memory_type=str(d.get("memory_type", "Episodic")).lower(),
        ),
        metadata=EngramMetadata(
            created_at=int(d.get("created_at", 0)),
            last_accessed=int(d.get("last_accessed", 0)),
            access_count=int(d.get("access_count", 0)),
            tags=list(d.get("tags", [])),
        ),
        confidence=float(d.get("confidence", 0.5)),
        consolidated=bool(d.get("consolidated", False)),
    )


class EngramAPI:
    """High-level API for biological memory with emotional weighting.

    The engram system stores memories with emotional valence and biological
    importance scores that control retention strength and decay rate.
    Memories undergo Ebbinghaus decay over time, with emotional and
    frequently-accessed memories being reinforced and preserved longer.

    The system supports three memory types. Episodic memories capture
    specific events and interactions. Semantic memories are abstracted
    patterns distilled from clusters of similar episodic memories during
    consolidation cycles. Procedural memories represent learned skills
    and have the strongest base retention.

    Use `.to_dict()` on any returned object if you need the raw dictionary form.
    """

    __slots__ = ("_tools",)

    def __init__(self, engine_tools: Any) -> None:
        """Initialize EngramAPI with engine tools reference.

        The engine_tools parameter provides access to the underlying Rust
        engram implementation through the FFI boundary.
        """
        self._tools = engine_tools

    async def store(
        self,
        content: str,
        valence: float = 0.0,
        importance: float = 0.5,
        tags: Optional[list[str]] = None,
    ) -> str:
        """Store content in the engram system with emotional properties.

        The content is embedded into a vector representation and stored
        alongside emotional valence and biological importance scores.
        Valence ranges from -1.0 (very negative) to 1.0 (very positive),
        while importance ranges from 0.0 (forgettable) to 1.0 (critical).
        Values outside these ranges are automatically clamped.

        The tags parameter provides optional context labels for filtering
        and categorization during recall operations.

        Returns the unique engram ID as a string. Raises IrvinValidationError
        if the content is empty or whitespace-only.
        """
        if not content or not content.strip():
            raise IrvinValidationError("content cannot be empty")

        clamped_valence = _clamp(valence, -1.0, 1.0)
        clamped_importance = _clamp(importance, 0.0, 1.0)
        effective_tags = list(tags) if tags else []

        return await self._tools.store(
            content, clamped_valence, clamped_importance, effective_tags
        )

    async def recall(
        self,
        query: str,
        top_k: Optional[int] = None,
        emotional_context: Optional[float] = None,
    ) -> RecallResult:
        """Recall engrams matching a query with optional emotional filtering.

        Searches the engram store for memories semantically similar to the
        query, ranked by importance and recency. The top_k parameter limits
        the number of results returned, defaulting to 10 when not specified.

        When emotional_context is provided as a float between -1.0 and 1.0,
        the Rust layer filters results to engrams whose valence is within
        0.5 of the given value. This enables mood-congruent recall where
        the current emotional state influences which memories surface. A
        negative context value surfaces negatively-valenced memories while
        a positive context surfaces positively-valenced ones.

        When emotional_context is None, no valence filtering is applied and
        all engrams above the importance threshold are returned.

        Returns a RecallResult with ``active_memories`` and ``blocked_memories``
        lists. Use .to_dict() on the result if you need the raw dictionary form.

        Raises IrvinValidationError if query is empty or top_k < 1.
        """
        if not query or not query.strip():
            raise IrvinValidationError("query cannot be empty")

        effective_top_k = top_k if top_k is not None else 10
        if effective_top_k < 1:
            raise IrvinValidationError("top_k must be at least 1")

        raw = await self._tools.recall(query, effective_top_k, emotional_context)
        items = safe_json_parse(raw, context="engram recall")

        if isinstance(items, dict):
            active_raw = (
                items.get("active")
                or items.get("active_memories")
                or items.get("raw")
                or []
            )
            blocked_raw = items.get("blocked") or items.get("blocked_memories") or []

            active = [
                _engram_from_flat_dict(d)
                for d in active_raw
                if isinstance(d, dict)
            ]
            blocked = [
                _engram_from_flat_dict(d)
                for d in blocked_raw
                if isinstance(d, dict)
            ]
            return RecallResult(active_memories=active, blocked_memories=blocked)

        if isinstance(items, list):
            active = [
                _engram_from_flat_dict(d)
                for d in items
                if isinstance(d, dict)
            ]
            return RecallResult(active_memories=active, blocked_memories=[])

        return RecallResult(active_memories=[], blocked_memories=[])

    async def apply_decay(self, factor: float) -> int:
        """Apply Ebbinghaus decay curve to all unconsolidated engrams.

        The factor parameter controls decay intensity, ranging from 0.0
        (maximum decay, memories fade quickly) to 1.0 (no decay, memories
        are fully preserved). Intermediate values provide proportional
        decay effects. Values outside this range are automatically clamped.

        Only episodic memories that have not yet been consolidated into
        semantic form are affected. Consolidated memories are protected
        from decay.

        Returns the number of engrams that were affected by the decay
        operation. Raises IrvinInternalError if the operation fails.
        """
        clamped_factor = _clamp(factor, 0.0, 1.0)
        return await self._tools.apply_decay(clamped_factor)

    async def apply_feedback(
        self,
        engram_id: str,
        feedback_type: Union[str, FeedbackType],
    ) -> dict[str, Any]:
        """Apply feedback signal to reinforce or weaken an engram.

        Positive feedback increases importance and reduces decay rate,
        making the memory more likely to be retained and recalled.
        Negative feedback decreases importance and accelerates decay.
        Ignored feedback slightly increases decay without changing importance.

        The remember signal marks the memory as permanent with maximum
        importance and zero decay. The forget signal marks it for deletion
        with minimum importance and maximum decay.

        The engram_id must be a valid UUID string. The feedback_type can
        be either a FeedbackType enum value or one of the strings:
        "positive", "negative", "ignored", "remember", "forget".
        """
        if not engram_id or not engram_id.strip():
            raise IrvinValidationError("engram_id cannot be empty")

        if isinstance(feedback_type, str):
            resolved_type = FeedbackType.from_string(feedback_type)
        elif isinstance(feedback_type, FeedbackType):
            resolved_type = feedback_type
        else:
            raise IrvinInternalError(
                f"feedback_type must be str or FeedbackType, got {type(feedback_type)}"
            )

        raw = await self._tools.apply_feedback(engram_id, resolved_type.value)
        result = safe_json_parse(raw, context="engram feedback")

        if isinstance(result, dict) and result.get("status") != "applied":
            raise IrvinInternalError(
                f"Feedback not applied for engram {engram_id}: {result}"
            )

        return result if isinstance(result, dict) else {"status": "applied", "raw": result}
