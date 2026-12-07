"""Irvin SDK public API surface.

This package exposes the Irvin enterprise LLM context compression and
orchestration engine to Python through a PyO3 binary extension built by
maturin. The Rust core lives in the irvin-sdk crate and is compiled into
the irvin.irvin_core native module. Everything else in this package is
pure Python that wraps, extends, or composes those native primitives
into a higher level API.

The typical entry point is the irvin_session async context manager
exported from irvin.api. It boots the engine, yields an IrvinSession
with access to every subsystem (graph, lsp, memory, search, guardian,
sandbox, git, telemetry, risk, stats, security, license, mcp, changelog,
historian, swarm), and shuts the engine down on exit. Agent based
workflows such as run, heal, edit, consolidate, loops and swarms are
built on top of the session through the Agent and AgentSet classes
exported from irvin.agent.

Imports are organized in three layers. The first block brings in every
symbol re-exported from the Rust binary extension. If the native module
is missing because the package was installed without compilation the
import is caught, a flag is set, and the original error is preserved so
require_rust can surface it on demand. The second block imports pure
Python dataclasses, enums and exceptions that model the wire format
between Python and Rust. The third block imports the Agent workflow API
which depends on both previous layers.

Lazy loading through __getattr__ is reserved for irvin_session and
IrvinSession only. Those two symbols pull in the full engine bootstrap
chain and are only materialized when a caller actually asks for them,
which keeps a bare import irvin cheap for tooling that only needs type
information or exception classes.
"""
from __future__ import annotations

import os as _os
import sys as _sys
import ctypes as _ctypes
from pathlib import Path as _Path

_pkg_dir = str(_Path(__file__).parent.resolve())
_libs_dir = _os.path.join(_pkg_dir, "libs")

_paths_to_add = [_pkg_dir]
if _os.path.isdir(_libs_dir):
    _paths_to_add.append(_libs_dir)

_existing_ld = _os.environ.get("LD_LIBRARY_PATH", "")
_existing_parts = _existing_ld.split(":") if _existing_ld else []
for _p in _paths_to_add:
    if _p not in _existing_parts:
        _existing_parts.insert(0, _p)
_os.environ["LD_LIBRARY_PATH"] = ":".join(_existing_parts)

if _os.path.isdir(_libs_dir):
    _ort_candidates = [
        _os.path.join(_libs_dir, "libonnxruntime.so"),
        _os.path.join(_libs_dir, "libonnxruntime.so.1.30.0"),
    ]
    for _ort_path in _ort_candidates:
        if _os.path.isfile(_ort_path):
            _os.environ["ORT_DYLIB_PATH"] = _ort_path
            break

_ort_dylib = _os.environ.get("ORT_DYLIB_PATH")
if _ort_dylib and _os.path.isfile(_ort_dylib):
    try:
        _ctypes.CDLL(_ort_dylib, mode=_ctypes.RTLD_GLOBAL)
    except OSError:
        pass

__version__ = "1.0.0"

try:
    from .irvin_core import (
        IrvinEnginePy,
        GraphTools,
        LspTools,
        SandboxTools,
        SkillTools,
        MemoryTools,
        LicenseTools,
        McpServerPy,
        FileOpResult,
        DiagnosticInfo,
        HealingResult,
        SkillMatch,
        ValidationResult,
        ToolSchema,
        AsyncJsonStream,
        SearchTools,
        HistorianTools,
        TelemetryTools,
        RiskTools,
        GitTools,
        GitHubTools,
        StatsTools,
        SecurityTools,
        LiveAgentPy,
        IrvinGitHubError,
        IrvinGitHubAccessError,
        IrvinGitHubAuthError,
        IrvinGitHubRateLimitError,
    )
    _RUST_AVAILABLE = True
    _IMPORT_ERROR: ImportError | None = None
except ImportError as import_error:
    _RUST_AVAILABLE = False
    _IMPORT_ERROR = import_error

from .types import (
    CompressionResult,
    MemoryEntry,
    MemoryPriority,
    HealthStatus,
    CodeLocation,
    Diagnostic,
    SandboxOutput,
    LoopInfo,
    RiskAssessment,
    RiskTier,
    LoopStatus,
    LicenseInfo,
)

from .agent import (
    Agent,
    AgentSet,
    AgentEngramView,
    AgentMemoryView,
    AgentMetrics,
    AgentResult,
    ExecutionReport,
    Provider,
    Secret,
    SwarmReport,
    AgentBuildError,
)

from .exceptions import (
    IrvinBaseError,
    IrvinConfigError,
    IrvinModelError,
    IrvinNetworkError,
    IrvinStorageError,
    IrvinInferenceError,
    IrvinLspError,
    IrvinGuardianError,
    IrvinLicenseError,
    IrvinSandboxError,
    IrvinProviderError,
    IrvinCompressionError,
    IrvinMemoryError,
    IrvinValidationError,
    IrvinRateLimitError,
    IrvinInternalError,
    IrvinNotInitializedError,
    IrvinFeatureDisabledError,
    IrvinTimeoutError,
    IrvinLlmError,
    IrvinSkillError,
    IrvinStreamError,
    IrvinSwarmError,
)


def require_rust() -> None:
    """Ensure the Rust binary extension is importable.

    Call this early in CLI entry points, test fixtures, or any code path
    that cannot operate without the native engine. When the extension
    failed to load at module import time the original ImportError is
    re-raised with an additional hint pointing at the maturin develop
    command, so the user sees both the root cause and the fix in a
    single traceback. When the extension loaded successfully this
    function is a no-op and returns None.
    """
    if not _RUST_AVAILABLE:
        detail = str(_IMPORT_ERROR) if _IMPORT_ERROR is not None else "unknown cause"
        raise ImportError(
            f"The Irvin Rust extension could not be loaded: {detail}. "
            "Rebuild it with: maturin develop --release"
        ) from _IMPORT_ERROR


__all__ = [
    "IrvinEnginePy",
    "GraphTools",
    "LspTools",
    "SandboxTools",
    "SkillTools",
    "ChangelogTools",
    "EngramTools",
    "SwarmTools",
    "CircuitBreakerTools",
    "MemoryTools",
    "LicenseTools",
    "McpServerPy",
    "FileOpResult",
    "DiagnosticInfo",
    "HealingResult",
    "SkillMatch",
    "ValidationResult",
    "ToolSchema",
    "AsyncJsonStream",
    "SearchTools",
    "HistorianTools",
    "TelemetryTools",
    "RiskTools",
    "GitTools",
    "GitHubTools",
    "StatsTools",
    "SecurityTools",
    "LiveAgentPy",
    "CompressionResult",
    "MemoryEntry",
    "MemoryPriority",
    "HealthStatus",
    "CodeLocation",
    "Diagnostic",
    "SandboxOutput",
    "LoopInfo",
    "RiskAssessment",
    "RiskTier",
    "LoopStatus",
    "LicenseInfo",
    "Agent",
    "AgentSet",
    "AgentEngramView",
    "AgentMemoryView",
    "AgentMetrics",
    "AgentResult",
    "ExecutionReport",
    "Provider",
    "Secret",
    "SwarmReport",
    "AgentBuildError",
    "IrvinBaseError",
    "IrvinConfigError",
    "IrvinModelError",
    "IrvinNetworkError",
    "IrvinStorageError",
    "IrvinInferenceError",
    "IrvinLspError",
    "IrvinGuardianError",
    "IrvinLicenseError",
    "IrvinSandboxError",
    "IrvinProviderError",
    "IrvinCompressionError",
    "IrvinMemoryError",
    "IrvinValidationError",
    "IrvinRateLimitError",
    "IrvinInternalError",
    "IrvinNotInitializedError",
    "IrvinFeatureDisabledError",
    "IrvinTimeoutError",
    "IrvinLlmError",
    "IrvinSkillError",
    "IrvinStreamError",
    "IrvinSwarmError",
    "IrvinGitHubError",
    "IrvinGitHubAccessError",
    "IrvinGitHubAuthError",
    "IrvinGitHubRateLimitError",
    "require_rust",
    "__version__",
]


def __getattr__(name: str):
    """Defer loading of irvin_session and IrvinSession until first access.

    These two symbols live in irvin.api, which transitively imports the
    engine bootstrap chain. Deferring them keeps import irvin fast for
    callers that only need exception classes, dataclasses, or static
    analysis tooling. Every other public symbol is imported eagerly at
    the top of this module and never reaches this hook.
    """
    if name == "irvin_session":
        from .api import irvin_session
        return irvin_session
    if name == "IrvinSession":
        from .api import IrvinSession
        return IrvinSession
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
