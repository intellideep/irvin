"""Typed dataclasses and enums for the Irvin SDK Python facade.

This module defines the public data transfer objects exchanged between the
Python facade and the Rust engine through the PyO3 boundary. Every type is
pure data with no side effects, no I/O, and no dependency on the engine
runtime. Importing this module never triggers engine initialization.

Types fall into three categories. Enums represent closed sets of states
such as memory priority, loop status, and risk tier. Dataclasses model
structured records returned by subsystems such as compression results,
memory entries, search hits, and historian timelines. The Tool and
ToolCall dataclasses model the function calling protocol used between the
Python orchestration layer and the LLM providers.

All deserialization entry points accept either a JSON string or an already
parsed dictionary, so callers do not need to know which form the FFI
layer returned. Invalid or missing fields fall back to safe defaults
instead of raising, because these types are consumed by higher level APIs
that already perform their own validation.

Every dataclass implements both `from_dict()` for deserialization and
`to_dict()` for serialization, ensuring a consistent API surface across
all typed objects. Callers can always convert any result to its raw
dictionary form using `.to_dict()` when needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, TYPE_CHECKING, Union

from ._json import lenient_json_dict as _coerce_dict

if TYPE_CHECKING:
    from .agent import SwarmReport


_JSON_INPUT = Union[str, dict, list, Any]


class MemoryPriority(str, Enum):
    """Priority level controlling memory retrieval similarity threshold.

    Critical entries bypass the similarity threshold and are always included
    in recall results. High priority entries require moderate semantic
    similarity. Normal priority is the default for user preferences and
    past corrections. Low priority entries require very high similarity to
    surface, suitable for historical context that should only appear when
    directly relevant.
    """

    CRITICAL = "critical"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"

    @classmethod
    def coerce(cls, value: Any) -> MemoryPriority:
        """Resolve an arbitrary value into a MemoryPriority member.

        Accepts enum members, their string values case insensitively, and
        falls back to NORMAL for unknown inputs so that deserialization
        never raises on stale or extended priority values coming from the
        Rust layer.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            for member in cls:
                if member.value == normalized:
                    return member
        return cls.NORMAL


class LoopStatus(str, Enum):
    """Lifecycle status of an autonomous execution loop.

    A loop transitions from IDLE to RUNNING when started, can be PAUSED by
    the user, and reaches one of the three terminal states COMPLETED,
    FAILED, or CANCELLED. Terminal states are sticky and cannot transition
    back to RUNNING without creating a new loop.
    """

    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        """True when the loop has reached a final non resumable state."""
        return self in (
            LoopStatus.COMPLETED,
            LoopStatus.FAILED,
            LoopStatus.CANCELLED,
        )

    @property
    def is_active(self) -> bool:
        """True when the loop is currently executing or eligible to run."""
        return self in (LoopStatus.RUNNING, LoopStatus.PAUSED)


class RiskTier(str, Enum):
    """Classification bucket for code mutation risk scores.

    The risk engine maps numeric scores from 0 to 100 into four tiers.
    LOW tier changes proceed automatically. MEDIUM tier changes may
    require confirmation in smart approval mode. HIGH and CRITICAL tiers
    always require explicit approval and, above a configurable threshold,
    a written justification.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class CompressionResult:
    """Output of the ONNX compression pipeline for a block sequence.

    Contains the original and compressed token counts, the compression
    ratio as a fraction of retained tokens, the semantic integrity score
    produced by the verifier model, and the compressed message list ready
    to be forwarded to the LLM provider.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio: float
    integrity_score: float
    messages: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def from_json(cls, raw: _JSON_INPUT) -> CompressionResult:
        """Build a CompressionResult from a JSON string or dictionary."""
        data = _coerce_dict(raw, context="compression result")
        return cls(
            original_tokens=int(data.get("original_tokens", 0)),
            compressed_tokens=int(data.get("compressed_tokens", 0)),
            tokens_saved=int(data.get("tokens_saved", 0)),
            compression_ratio=float(data.get("compression_ratio", 1.0)),
            integrity_score=float(data.get("integrity_score", 0.0)),
            messages=list(data.get("messages", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "original_tokens": self.original_tokens,
            "compressed_tokens": self.compressed_tokens,
            "tokens_saved": self.tokens_saved,
            "compression_ratio": self.compression_ratio,
            "integrity_score": self.integrity_score,
            "messages": list(self.messages),
        }

    @property
    def is_high_integrity(self) -> bool:
        """True when the verifier scored the result above the fallback threshold."""
        return self.integrity_score >= 0.80


@dataclass
class MemoryEntry:
    """Long term memory entry indexed by the memory subsystem.

    Each entry stores free form content with a priority level that governs
    the similarity threshold required for retrieval, a set of tags for
    categorical filtering, and a creation timestamp in seconds since the
    Unix epoch used for recency scoring.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    id: str
    content: str
    priority: MemoryPriority
    tags: list[str] = field(default_factory=list)
    created_at: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEntry:
        """Build a MemoryEntry from a dictionary with defensive priority coercion."""
        if not isinstance(data, dict):
            raise TypeError(
                f"MemoryEntry.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            id=str(data.get("id", "")),
            content=str(data.get("content", "")),
            priority=MemoryPriority.coerce(data.get("priority", "normal")),
            tags=list(data.get("tags", [])),
            created_at=int(data.get("created_at", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "content": self.content,
            "priority": self.priority.value if isinstance(self.priority, MemoryPriority) else str(self.priority),
            "tags": list(self.tags),
            "created_at": self.created_at,
        }


@dataclass
class HealthStatus:
    """Engine health snapshot with subsystem availability flags.

    The status field is a human readable label such as running, degraded,
    or stopped. The is_operational flag is True when the engine can accept
    requests even if some optional subsystems are unavailable. Each
    subsystem flag reflects whether that component initialized successfully
    during engine startup.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    status: str
    is_operational: bool
    graph_available: bool = False
    memory_available: bool = False
    llm_available: bool = False
    pipeline_available: bool = False
    lsp_available: bool = False

    @classmethod
    def from_json(cls, raw: _JSON_INPUT) -> HealthStatus:
        """Build a HealthStatus from a JSON string or dictionary."""
        data = _coerce_dict(raw, context="health status")
        return cls(
            status=str(data.get("status", "unknown")),
            is_operational=bool(data.get("is_operational", False)),
            graph_available=bool(data.get("graph_available", False)),
            memory_available=bool(data.get("memory_available", False)),
            llm_available=bool(data.get("llm_available", False)),
            pipeline_available=bool(data.get("pipeline_available", False)),
            lsp_available=bool(data.get("lsp_available", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "status": self.status,
            "is_operational": self.is_operational,
            "graph_available": self.graph_available,
            "memory_available": self.memory_available,
            "llm_available": self.llm_available,
            "pipeline_available": self.pipeline_available,
            "lsp_available": self.lsp_available,
        }


@dataclass
class CodeLocation:
    """Resolved code location from LSP, Code Graph, or hybrid search.

    The source field indicates which resolver produced the location and
    takes values such as lsp, graph, or hybrid. The symbol field is
    populated when the location points to a named entity and is None for
    raw line references.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    file_path: str
    line: int
    column: int
    symbol: Optional[str] = None
    source: str = "unknown"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CodeLocation:
        """Build a CodeLocation from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"CodeLocation.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            file_path=str(data.get("file_path", "")),
            line=int(data.get("line", 0)),
            column=int(data.get("column", 0)),
            symbol=data.get("symbol"),
            source=str(data.get("source", "unknown")),
        )

    @classmethod
    def from_ffi(cls, ffi_obj: Any) -> CodeLocation:
        """Construct CodeLocation from a Rust PyO3 boundary object.

        The ffi_obj parameter is expected to expose file_path, line,
        column, symbol, and source attributes as returned by the native
        LSP and Graph tools. Uses getattr with safe defaults so that
        partially populated FFI objects never raise.
        """
        return cls(
            file_path=getattr(ffi_obj, "file_path", ""),
            line=getattr(ffi_obj, "line", 0),
            column=getattr(ffi_obj, "column", 0),
            symbol=getattr(ffi_obj, "symbol", None),
            source=getattr(ffi_obj, "source", "unknown"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "file_path": self.file_path,
            "line": self.line,
            "column": self.column,
            "symbol": self.symbol,
            "source": self.source,
        }

    @property
    def display(self) -> str:
        """Return the conventional file:line:column display string."""
        return f"{self.file_path}:{self.line}:{self.column}"

    @property
    def display_location(self) -> str:
        """Alias for display, kept for backward compatibility."""
        return self.display


@dataclass
class Diagnostic:
    """Single LSP diagnostic mapped from the Rust DiagnosticInfo struct.

    Severity is a lowercase string taking the values error, warning,
    information, or hint. The source field identifies the language server
    that produced the diagnostic and code is the server specific error
    identifier when available.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    line: int
    column: int
    severity: str
    message: str
    source: Optional[str] = None
    code: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Diagnostic:
        """Build a Diagnostic from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"Diagnostic.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            line=int(data.get("line", 0)),
            column=int(data.get("column", 0)),
            severity=str(data.get("severity", "unknown")),
            message=str(data.get("message", "")),
            source=data.get("source"),
            code=data.get("code"),
        )

    @classmethod
    def from_ffi(cls, ffi_obj: Any) -> Diagnostic:
        """Construct Diagnostic from a Rust PyO3 boundary object.

        The ffi_obj parameter is expected to expose line, column,
        severity, message, source, and code attributes as returned by
        the native LSP tools. Uses getattr with safe defaults so that
        partially populated FFI objects never raise.
        """
        return cls(
            line=getattr(ffi_obj, "line", 0),
            column=getattr(ffi_obj, "column", 0),
            severity=getattr(ffi_obj, "severity", "unknown"),
            message=getattr(ffi_obj, "message", ""),
            source=getattr(ffi_obj, "source", None),
            code=getattr(ffi_obj, "code", None),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "line": self.line,
            "column": self.column,
            "severity": self.severity,
            "message": self.message,
            "source": self.source,
            "code": self.code,
        }

    @property
    def is_error(self) -> bool:
        """True when the diagnostic represents a compilation error."""
        return self.severity.lower() == "error"

    @property
    def is_warning(self) -> bool:
        """True when the diagnostic represents a warning."""
        return self.severity.lower() == "warning"


@dataclass
class SandboxOutput:
    """Execution result from the secure sandbox.

    Captures the exit code, captured standard streams, wall clock duration,
    and two abnormal termination flags. The timed_out flag is set when the
    command exceeded its configured timeout. The seccomp_killed flag is set
    when the process attempted a syscall blocked by the seccomp filter.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False
    seccomp_killed: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SandboxOutput:
        """Build a SandboxOutput from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"SandboxOutput.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            exit_code=int(data.get("exit_code", 0)),
            stdout=str(data.get("stdout", "")),
            stderr=str(data.get("stderr", "")),
            duration_ms=int(data.get("duration_ms", 0)),
            timed_out=bool(data.get("timed_out", False)),
            seccomp_killed=bool(data.get("seccomp_killed", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
            "seccomp_killed": self.seccomp_killed,
            "success": self.success,
        }

    @property
    def success(self) -> bool:
        """True only when the process exited cleanly without abnormal termination."""
        return (
            self.exit_code == 0
            and not self.timed_out
            and not self.seccomp_killed
        )

    @property
    def duration_secs(self) -> float:
        """Wall clock duration expressed in seconds."""
        return self.duration_ms / 1000.0


@dataclass
class LoopInfo:
    """Snapshot of an autonomous execution loop state and progress.

    The progress field is a float between 0.0 and 1.0 representing the
    fraction of iterations completed. The total_tokens_used field tracks
    cumulative LLM token consumption across all iterations for budget
    enforcement.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    loop_id: str
    goal: str
    status: LoopStatus
    current_iteration: int
    max_iterations: int
    progress: float
    total_tokens_used: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoopInfo:
        """Build a LoopInfo from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"LoopInfo.from_dict expects a dict, got {type(data).__name__}"
            )
        status_value = data.get("status", "idle")
        if isinstance(status_value, str):
            try:
                status = LoopStatus(status_value)
            except ValueError:
                status = LoopStatus.IDLE
        elif isinstance(status_value, LoopStatus):
            status = status_value
        else:
            status = LoopStatus.IDLE

        return cls(
            loop_id=str(data.get("loop_id", "")),
            goal=str(data.get("goal", "")),
            status=status,
            current_iteration=int(data.get("current_iteration", 0)),
            max_iterations=int(data.get("max_iterations", 0)),
            progress=float(data.get("progress", 0.0)),
            total_tokens_used=int(data.get("total_tokens_used", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "loop_id": self.loop_id,
            "goal": self.goal,
            "status": self.status.value if isinstance(self.status, LoopStatus) else str(self.status),
            "current_iteration": self.current_iteration,
            "max_iterations": self.max_iterations,
            "progress": self.progress,
            "total_tokens_used": self.total_tokens_used,
        }

    @property
    def is_complete(self) -> bool:
        """True when the loop has reached a terminal status."""
        return self.status.is_terminal


@dataclass
class RiskAssessment:
    """Composite risk evaluation for a proposed code mutation.

    The score is an integer from 0 to 100 computed by summing individual
    signal contributions. The tier is the RiskTier bucket the score falls
    into. The signals list contains the individual RiskSignal objects that
    contributed to the score. Guardian violations are rule enforcement
    failures detected independently of the numeric scoring.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    score: int
    tier: RiskTier
    blast_radius: int
    approval_required: bool
    justification_required: bool
    signals: list[dict[str, Any]] = field(default_factory=list)
    guardian_violations: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RiskAssessment:
        """Build a RiskAssessment from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"RiskAssessment.from_dict expects a dict, got {type(data).__name__}"
            )
        tier_value = data.get("tier", "low")
        if isinstance(tier_value, str):
            try:
                tier = RiskTier(tier_value)
            except ValueError:
                tier = RiskTier.LOW
        elif isinstance(tier_value, RiskTier):
            tier = tier_value
        else:
            tier = RiskTier.LOW

        return cls(
            score=int(data.get("score", 0)),
            tier=tier,
            blast_radius=int(data.get("blast_radius", 0)),
            approval_required=bool(data.get("approval_required", False)),
            justification_required=bool(data.get("justification_required", False)),
            signals=list(data.get("signals", [])),
            guardian_violations=list(data.get("guardian_violations", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "score": self.score,
            "tier": self.tier.value if isinstance(self.tier, RiskTier) else str(self.tier),
            "blast_radius": self.blast_radius,
            "approval_required": self.approval_required,
            "justification_required": self.justification_required,
            "signals": list(self.signals),
            "guardian_violations": list(self.guardian_violations),
        }

    @property
    def is_critical(self) -> bool:
        """True when the assessment falls in the critical tier."""
        return self.tier is RiskTier.CRITICAL


@dataclass
class LicenseInfo:
    """Active license tier, validity state, and enabled feature gates.

    The tier field takes the values free, pro, or enterprise. The
    fingerprint is the SHA-256 hash of the machine hardware identifiers
    the license is bound to. The features list contains the names of the
    optional capabilities unlocked by the active license.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    tier: str
    is_valid: bool
    fingerprint: str
    licensee: Optional[str] = None
    expires: Optional[str] = None
    features: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LicenseInfo:
        """Build a LicenseInfo from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"LicenseInfo.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            tier=str(data.get("tier", "free")),
            is_valid=bool(data.get("is_valid", False)),
            fingerprint=str(data.get("fingerprint", "")),
            licensee=data.get("licensee"),
            expires=data.get("expires"),
            features=list(data.get("features", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "tier": self.tier,
            "is_valid": self.is_valid,
            "fingerprint": self.fingerprint,
            "licensee": self.licensee,
            "expires": self.expires,
            "features": list(self.features),
        }

    @property
    def is_pro(self) -> bool:
        """True when the license is valid and above the free tier."""
        return self.tier != "free" and self.is_valid

    def has_feature(self, name: str) -> bool:
        """Check whether a specific feature flag is enabled case insensitively."""
        normalized = name.strip().lower()
        return any(feature.lower() == normalized for feature in self.features)


@dataclass
class SearchChunk:
    """Single code chunk returned by the hybrid search engine.

    Each chunk corresponds to a semantic unit extracted from the code graph,
    typically a function, class, or top level statement. The chunk_type
    field mirrors the underlying EntityType from the Rust layer.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    content: str
    file_path: str
    start_line: int
    end_line: int
    symbol: Optional[str] = None
    chunk_type: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchChunk:
        """Build a SearchChunk from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"SearchChunk.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            content=str(data.get("content", "")),
            file_path=str(data.get("file_path", "")),
            start_line=int(data.get("start_line", 0)),
            end_line=int(data.get("end_line", 0)),
            symbol=data.get("symbol"),
            chunk_type=str(data.get("chunk_type", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "content": self.content,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "symbol": self.symbol,
            "chunk_type": self.chunk_type,
        }


@dataclass
class SearchResult:
    """Scored result from a hybrid search query.

    The score field is the fused relevance combining BM25 lexical matching
    and vector cosine similarity weighted by the alpha parameter. The
    individual bm25_score and vector_score fields expose the raw signals
    for debugging and ranking tuning. The formatted_context field contains
    the chunk wrapped in a graph expanded context block ready for prompt
    injection.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    chunk: SearchChunk
    score: float
    bm25_score: float
    vector_score: float
    formatted_context: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchResult:
        """Build a SearchResult from a dictionary, constructing the nested chunk."""
        if not isinstance(data, dict):
            raise TypeError(
                f"SearchResult.from_dict expects a dict, got {type(data).__name__}"
            )
        chunk_data = data.get("chunk", {})
        chunk = (
            chunk_data
            if isinstance(chunk_data, SearchChunk)
            else SearchChunk.from_dict(chunk_data)
        )
        return cls(
            chunk=chunk,
            score=float(data.get("score", 0.0)),
            bm25_score=float(data.get("bm25_score", 0.0)),
            vector_score=float(data.get("vector_score", 0.0)),
            formatted_context=str(data.get("formatted_context", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "chunk": self.chunk.to_dict(),
            "score": self.score,
            "bm25_score": self.bm25_score,
            "vector_score": self.vector_score,
            "formatted_context": self.formatted_context,
        }


@dataclass
class HistorianEntry:
    """Single commit entry from the historian timeline.

    The timestamp is stored as seconds since the Unix epoch for easy
    sorting and range filtering. The symbols_changed and files_changed
    lists are extracted from the commit message and diff by the indexer
    and may be empty for commits that only touched configuration or
    documentation files.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    commit_hash: str
    timestamp: int
    author: str
    message: str
    symbols_changed: list[str] = field(default_factory=list)
    files_changed: list[str] = field(default_factory=list)
    narrative: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HistorianEntry:
        """Build a HistorianEntry from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"HistorianEntry.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            commit_hash=str(data.get("commit_hash", "")),
            timestamp=int(data.get("timestamp", 0)),
            author=str(data.get("author", "")),
            message=str(data.get("message", "")),
            symbols_changed=list(data.get("symbols_changed", [])),
            files_changed=list(data.get("files_changed", [])),
            narrative=str(data.get("narrative", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "commit_hash": self.commit_hash,
            "timestamp": self.timestamp,
            "author": self.author,
            "message": self.message,
            "symbols_changed": list(self.symbols_changed),
            "files_changed": list(self.files_changed),
            "narrative": self.narrative,
        }


@dataclass
class HistorianQueryResult:
    """Aggregated result from a historian narrative query.

    The narrative field contains the natural language summary generated by
    the historian subsystem combining commit messages, affected symbols,
    and temporal patterns. The entries list contains the raw HistorianEntry
    objects that contributed to the narrative for downstream processing.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    query: str
    narrative: str
    entries: list[HistorianEntry] = field(default_factory=list)
    count: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HistorianQueryResult:
        """Build a HistorianQueryResult from a dictionary."""
        if not isinstance(data, dict):
            raise TypeError(
                f"HistorianQueryResult.from_dict expects a dict, got {type(data).__name__}"
            )
        entries = [
            HistorianEntry.from_dict(entry)
            if isinstance(entry, dict)
            else entry
            for entry in data.get("entries", [])
        ]
        return cls(
            query=str(data.get("query", "")),
            narrative=str(data.get("narrative", "")),
            entries=entries,
            count=int(data.get("count", len(entries))),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "query": self.query,
            "narrative": self.narrative,
            "entries": [e.to_dict() for e in self.entries],
            "count": self.count,
        }

    def build_narrative(self) -> str:
        """Return the generated narrative string.

        Retained as a method for backward compatibility with code written
        against earlier versions of the SDK. New code should access the
        narrative attribute directly.
        """
        return self.narrative


@dataclass
class ModelInfo:
    """Metadata about an LLM model exposed by a provider.

    Cost fields are expressed in USD per one million tokens following the
    convention used by all major provider pricing pages. The optional
    cache cost fields are None when the model does not support prompt
    caching. The knowledge_cutoff and release_date fields are free form
    strings because providers do not agree on a standard format.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    id: str
    name: str
    max_context: int
    max_output: int
    supports_tools: bool
    supports_streaming: bool
    supports_vision: bool
    supports_web_search: bool
    input_cost_per_1m: float
    output_cost_per_1m: float
    cache_read_cost_per_1m: Optional[float] = None
    cache_write_cost_per_1m: Optional[float] = None
    knowledge_cutoff: Optional[str] = None
    release_date: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelInfo:
        """Build a ModelInfo from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"ModelInfo.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            max_context=int(data.get("max_context", 0)),
            max_output=int(data.get("max_output", 0)),
            supports_tools=bool(data.get("supports_tools", False)),
            supports_streaming=bool(data.get("supports_streaming", False)),
            supports_vision=bool(data.get("supports_vision", False)),
            supports_web_search=bool(data.get("supports_web_search", False)),
            input_cost_per_1m=float(data.get("input_cost_per_1m", 0.0)),
            output_cost_per_1m=float(data.get("output_cost_per_1m", 0.0)),
            cache_read_cost_per_1m=data.get("cache_read_cost_per_1m"),
            cache_write_cost_per_1m=data.get("cache_write_cost_per_1m"),
            knowledge_cutoff=data.get("knowledge_cutoff"),
            release_date=data.get("release_date"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "max_context": self.max_context,
            "max_output": self.max_output,
            "supports_tools": self.supports_tools,
            "supports_streaming": self.supports_streaming,
            "supports_vision": self.supports_vision,
            "supports_web_search": self.supports_web_search,
            "input_cost_per_1m": self.input_cost_per_1m,
            "output_cost_per_1m": self.output_cost_per_1m,
            "cache_read_cost_per_1m": self.cache_read_cost_per_1m,
            "cache_write_cost_per_1m": self.cache_write_cost_per_1m,
            "knowledge_cutoff": self.knowledge_cutoff,
            "release_date": self.release_date,
        }

    @property
    def supports_cache(self) -> bool:
        """True when the model advertises any prompt caching cost."""
        return (
            self.cache_read_cost_per_1m is not None
            or self.cache_write_cost_per_1m is not None
        )


@dataclass
class WebSearchConfig:
    """Configuration block for provider level web search behavior.

    The enabled flag gates whether the provider should perform web search
    at all. The max_results and sources fields are provider specific hints
    that may be ignored by adapters that do not support fine grained
    control. The location dict carries latitude and longitude keys when
    geo localized results are requested.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    enabled: bool = True
    max_results: Optional[int] = None
    sources: Optional[list[str]] = None
    location: Optional[dict[str, float]] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WebSearchConfig:
        """Build a WebSearchConfig from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"WebSearchConfig.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            enabled=bool(data.get("enabled", True)),
            max_results=data.get("max_results"),
            sources=data.get("sources"),
            location=data.get("location"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "enabled": self.enabled,
            "max_results": self.max_results,
            "sources": list(self.sources) if self.sources else None,
            "location": dict(self.location) if self.location else None,
        }


@dataclass
class WebSearchResult:
    """Aggregated result from a web search invocation.

    The results list contains provider specific search hit objects. The
    citations list contains normalized URLs extracted from the hits for
    attribution in generated content. The total_results field reflects the
    provider reported count which may exceed len(results) when pagination
    is applied.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    query: str
    results: list[dict[str, Any]] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    total_results: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WebSearchResult:
        """Build a WebSearchResult from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"WebSearchResult.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            query=str(data.get("query", "")),
            results=list(data.get("results", [])),
            citations=list(data.get("citations", [])),
            total_results=int(data.get("total_results", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "query": self.query,
            "results": list(self.results),
            "citations": list(self.citations),
            "total_results": self.total_results,
        }


@dataclass
class ToolCall:
    """Structured tool call produced by an LLM during function calling.

    The arguments field is a JSON encoded string as returned by the
    provider wire format. Use parse_arguments to obtain a typed dictionary
    ready for dispatch to the tool executor.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    id: str
    name: str
    arguments: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        """Build a ToolCall from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"ToolCall.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            arguments=str(data.get("arguments", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
        }

    def parse_arguments(self) -> dict[str, Any]:
        """Decode the JSON arguments string into a dictionary.

        Raises ValueError when the arguments payload is not valid JSON so
        that callers can distinguish between a malformed model output and
        a tool execution failure.
        """
        if not self.arguments:
            return {}
        try:
            parsed = json.loads(self.arguments)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"ToolCall '{self.name}' has invalid JSON arguments: {error}"
            ) from error
        if not isinstance(parsed, dict):
            raise ValueError(
                f"ToolCall '{self.name}' arguments must decode to a dict, "
                f"got {type(parsed).__name__}"
            )
        return parsed


@dataclass
class Tool:
    """Tool definition sent to the LLM for function calling registration.

    The parameters field is a JSON Schema object describing the argument
    shape the model should produce when invoking this tool. The schema is
    forwarded verbatim to the provider adapter which may transform it to
    match provider specific conventions.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    name: str
    description: str
    parameters: dict[str, Any]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Tool:
        """Build a Tool from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            raise TypeError(
                f"Tool.from_dict expects a dict, got {type(data).__name__}"
            )
        return cls(
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            parameters=dict(data.get("parameters", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": dict(self.parameters),
        }

    def to_json(self) -> str:
        """Serialize the parameters schema to a JSON string."""
        return json.dumps(self.parameters)


class ToolChoice(str, Enum):
    """Strategy the model should follow when deciding whether to call a tool.

    AUTO lets the model decide freely. NONE disables tool calling even when
    tools are registered. The required class method builds a provider
    specific forced tool selection payload that constrains the model to
    invoke exactly the named tool.
    """

    AUTO = "auto"
    NONE = "none"

    @staticmethod
    def required(tool_name: str) -> str:
        """Build a forced tool selection payload for the given tool name.

        Returns the tool name as a plain string which provider adapters
        translate into the wire format each family expects, such as the
        OpenAI object form or the Anthropic typed choice.
        """
        if not tool_name or not tool_name.strip():
            raise ValueError("tool_name cannot be empty")
        return tool_name


# Re-export SwarmReport for backward compatibility. The actual class lives
# in agent.py to avoid a circular import at module load time. Consumers
# that need the runtime class should import it from irvin.agent directly.
def __getattr__(name: str) -> Any:
    if name == "SwarmReport":
        from .agent import SwarmReport as _SwarmReport
        return _SwarmReport
    raise AttributeError(f"module 'irvin.types' has no attribute {name!r}")


__all__ = [
    "MemoryPriority",
    "LoopStatus",
    "RiskTier",
    "CompressionResult",
    "MemoryEntry",
    "HealthStatus",
    "CodeLocation",
    "Diagnostic",
    "SandboxOutput",
    "LoopInfo",
    "RiskAssessment",
    "LicenseInfo",
    "SearchChunk",
    "SearchResult",
    "HistorianEntry",
    "HistorianQueryResult",
    "ModelInfo",
    "WebSearchConfig",
    "WebSearchResult",
    "ToolCall",
    "Tool",
    "ToolChoice",
    "SwarmReport",
]
