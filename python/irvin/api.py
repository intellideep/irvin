"""High-level async API for Irvin SDK.

This module provides the primary entry point for interacting with the Irvin
engine through session-based workflows. The irvin_session context manager
handles engine lifecycle automatically, while IrvinSession exposes all
infrastructure tools that do not require agent identity.
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional, Union

from ._engine import create_engine
from ._json import safe_json_dict as _safe_json_parse

if TYPE_CHECKING:
    from .changelog import ChangelogAPI
    from .engram import EngramAPI
    from .git import GitAPI
    from .github import GitHubAPI
    from .graph import GraphAPI
    from .guardian import GuardianAPI
    from .historian import HistorianAPI
    from .irvin_core import IrvinEnginePy
    from .license import LicenseAPI
    from .lsp import LspAPI
    from .mcp import McpAPI
    from .memory import MemoryAPI
    from .risk import RiskAPI
    from .sandbox import SandboxAPI
    from .search import SearchAPI
    from .security import SecurityAPI
    from .skills import SkillsAPI
    from .stats import StatsAPI
    from .swarm import SwarmAPI
    from .telemetry import TelemetryAPI


@asynccontextmanager
async def irvin_session(
    workspace: Optional[Union[str, Path]] = None,
    models_path: Optional[Union[str, Path]] = None,
    subsystems: Optional[dict[str, Any]] = None,
    budget_usd: Optional[float] = None,
) -> AsyncIterator[IrvinSession]:
    """Create and safely close an Irvin engine session.

    This context manager initializes the Irvin engine with the provided
    configuration, yields an IrvinSession instance for use within the
    context block, and ensures proper shutdown even if exceptions occur.
    The engine is created asynchronously and all resources are cleaned up
    when the context exits.

    The workspace parameter accepts either a string path or a Path object.
    When None, the engine auto-detects the workspace by searching for
    .irvin.json in parent directories. The models_path parameter specifies
    where ONNX models are stored, defaulting to the workspace .irvin/models
    directory.

    The subsystems parameter allows overriding default subsystem configuration
    for LSP, memory, search, and other components. The budget_usd parameter
    sets a session-wide spending limit in USD. When set, any agent operation
    that would push the total cost above this amount fails fast with an
    IrvinBaseError.

    Example usage::

        async with irvin_session(workspace=".") as session:
            status = await session.git.status()
            print(status.branch)
    """
    engine = await create_engine(
        workspace_path=str(workspace) if workspace else None,
        models_path=str(models_path) if models_path else None,
        subsystems=subsystems,
        session_budget_usd=budget_usd,
    )

    try:
        yield IrvinSession(engine)
    finally:
        await engine.shutdown()


class IrvinSession:
    """Infrastructure session for the Irvin engine.

    This class exposes all infrastructure tools that operate at the session
    level and do not depend on agent identity. Tools include LSP for code
    intelligence, search for hybrid code retrieval, git for version control,
    risk assessment, sandbox execution, telemetry metrics, statistics tracking,
    security RBAC, license management, guardian rule enforcement, MCP server,
    changelog analysis, historian timeline queries, memory indexing, engram
    storage, code graph navigation, skill synthesis, and swarm orchestration.

    Agent-bound workflows such as run, heal, edit, consolidate, and as_loop
    live on the Agent class. Construct agents by passing this session instance
    to the Agent constructor along with provider configuration and credentials.

    Each tool property returns a cached API instance on first access.
    Subsequent accesses return the same instance, avoiding repeated object
    creation overhead.
    """

    __slots__ = ("_engine", "_api_cache")

    def __init__(self, engine: IrvinEnginePy) -> None:
        """Initialize session with engine reference and empty API cache."""
        self._engine = engine
        self._api_cache: dict[str, Any] = {}

    @property
    def metrics(self) -> dict[str, Any]:
        """Return the session-wide usage snapshot.

        The returned dictionary contains aggregated metrics for all operations
        performed during this session. Fields include runs for total execution
        count, llm_calls for language model invocations, input_tokens and
        output_tokens for token usage, cost_usd for accumulated spending, and
        budget_usd for the configured session limit if one was set.
        """
        return _safe_json_parse(
            self._engine.session_metrics(),
            context="session metrics",
        )

    async def compress(
        self,
        messages: list[dict[str, str]],
        session_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Compress messages using the ONNX compression pipeline.

        This method applies semantic compression to reduce token count while
        preserving critical information. Each message dictionary should contain
        role and content keys. The optional block_type key specifies the
        message category (system, user, assistant, tool_call, tool_output,
        constraint). When omitted, block_type defaults to the role value.

        The session_id parameter associates this compression with a specific
        conversation context, enabling stateful compression across multiple
        calls. When None, a new session context is created automatically.

        Returns a dictionary containing the compressed messages, original and
        compressed token counts, compression ratio, integrity score, and policy
        variant used. The integrity score ranges from 0.0 to 1.0, where higher
        values indicate better semantic preservation.
        """
        formatted = [
            (
                message.get("role", "user"),
                message.get("content", ""),
                message.get("block_type", message.get("role", "user")),
            )
            for message in messages
        ]

        raw = await self._engine.compress(formatted, session_id)
        return _safe_json_parse(raw, context="compression result")

    def health(self) -> dict[str, Any]:
        """Run a comprehensive health check on the engine and all subsystems.

        Performs detailed diagnostics through the telemetry subsystem including
        engine operational status, uptime, and per-subsystem availability
        flags for graph, LSP, memory, search, skills, historian, stats, and
        circuit breakers.

        Returns a dictionary with status field indicating overall health
        (running, degraded, or stopped), is_operational boolean for quick
        checks, uptime_secs, timestamp_unix, and a nested subsystems object
        with detailed availability and metrics for each component.
        """
        raw = self._engine.telemetry.get_health()
        return _safe_json_parse(raw, context="health check")

    def set_subsystems_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """Update subsystems configuration at runtime.

        This method allows modifying subsystem configuration for components
        like LSP, memory, search, and circuit breakers. The config parameter
        should be a dictionary matching the SubsystemsConfig schema.

        Returns the effective configuration after validation and merging with
        defaults. Raises IrvinConfigError when the JSON is malformed or
        contains invalid values.
        """
        config_json = json.dumps(config)
        raw = self._engine.set_subsystems_config(config_json)
        return _safe_json_parse(raw, context="subsystems config")

    def get_subsystems_config(self) -> dict[str, Any]:
        """Return the effective subsystems configuration.

        Retrieves the current configuration for all subsystems, including any
        overrides applied via set_subsystems_config or environment variables.
        The returned dictionary contains configuration for LSP, memory, search,
        guardian, sandbox, circuit breakers, and other components.
        """
        raw = self._engine.get_subsystems_config()
        return _safe_json_parse(raw, context="subsystems config")

    @property
    def lsp(self) -> LspAPI:
        """Access Language Server Protocol tools for code intelligence.

        Returns an LspAPI instance providing methods for finding symbol
        definitions and references, retrieving diagnostics, applying diffs
        with validation, and getting completions and signature help. The
        instance is cached after first access for performance.
        """
        if "lsp" not in self._api_cache:
            from .lsp import LspAPI

            self._api_cache["lsp"] = LspAPI(self._engine.lsp)
        return self._api_cache["lsp"]

    @property
    def guardian(self) -> GuardianAPI:
        """Access Guardian rule enforcement for code validation.

        Returns a GuardianAPI instance providing methods for validating diffs
        and file writes against configured rules, listing active rules, adding
        new rules, and reloading rule configuration from disk. The instance
        is cached after first access.
        """
        if "guardian" not in self._api_cache:
            from .guardian import GuardianAPI

            self._api_cache["guardian"] = GuardianAPI(self._engine)
        return self._api_cache["guardian"]

    @property
    def skills(self) -> SkillsAPI:
        """Access skill synthesis and recall for continuous learning.

        Returns a SkillsAPI instance providing methods for recalling relevant
        skills based on context queries and synthesizing new skills from
        successful interactions. The instance is cached after first access.
        """
        if "skills" not in self._api_cache:
            from .skills import SkillsAPI

            self._api_cache["skills"] = SkillsAPI(self._engine.skills)
        return self._api_cache["skills"]

    @property
    def graph(self) -> GraphAPI:
        """Access code graph navigation and analysis tools.

        Returns a GraphAPI instance providing methods for querying subgraphs
        by seed symbols, retrieving graph statistics, searching for code
        locations, and starting file watchers for automatic graph updates.
        The instance is cached after first access.
        """
        if "graph" not in self._api_cache:
            from .graph import GraphAPI

            self._api_cache["graph"] = GraphAPI(self._engine.graph)
        return self._api_cache["graph"]

    @property
    def sandbox(self) -> SandboxAPI:
        """Access secure sandbox execution for commands.

        Returns a SandboxAPI instance providing methods for executing commands
        and shell scripts in an isolated environment with resource limits,
        network restrictions, and syscall filtering. The instance is cached
        after first access.
        """
        if "sandbox" not in self._api_cache:
            from .sandbox import SandboxAPI

            self._api_cache["sandbox"] = SandboxAPI(self._engine.sandbox)
        return self._api_cache["sandbox"]

    @property
    def mcp(self) -> McpAPI:
        """Access Model Context Protocol server for tool exposure.

        Returns an McpAPI instance providing methods for initializing the MCP
        server, listing available tools, calling tools with parameters, and
        running the server in stdio or SSE mode. The instance is cached after
        first access.
        """
        if "mcp" not in self._api_cache:
            from .mcp import McpAPI

            self._api_cache["mcp"] = McpAPI(self._engine.mcp)
        return self._api_cache["mcp"]

    @property
    def telemetry(self) -> TelemetryAPI:
        """Access telemetry metrics and health monitoring.

        Returns a TelemetryAPI instance providing methods for retrieving system
        metrics in Prometheus format, checking engine health status, and
        recording compression operations for observability. The instance is
        cached after first access.
        """
        if "telemetry" not in self._api_cache:
            from .telemetry import TelemetryAPI

            self._api_cache["telemetry"] = TelemetryAPI(self._engine.telemetry)
        return self._api_cache["telemetry"]

    @property
    def search(self) -> SearchAPI:
        """Access hybrid code search combining BM25 and semantic embeddings.

        Returns a SearchAPI instance providing methods for performing hybrid
        searches with configurable weighting between lexical and semantic
        matching, indexing individual files, and retrieving index statistics.
        The instance is cached after first access.
        """
        if "search" not in self._api_cache:
            from .search import SearchAPI

            self._api_cache["search"] = SearchAPI(self._engine.search)
        return self._api_cache["search"]

    @property
    def risk(self) -> RiskAPI:
        """Access risk assessment for code changes.

        Returns a RiskAPI instance providing methods for evaluating the blast
        radius and risk level of proposed code modifications, including
        dependency impact analysis and Guardian violation detection. The
        instance is cached after first access.
        """
        if "risk" not in self._api_cache:
            from .risk import RiskAPI

            self._api_cache["risk"] = RiskAPI(self._engine.risk)
        return self._api_cache["risk"]

    @property
    def git(self) -> GitAPI:
        """Access Git version control operations.

        Returns a GitAPI instance providing methods for retrieving repository
        status, viewing diffs, creating commits, browsing log history, undoing
        commits with soft or hard reset, and pushing to remotes. The instance
        is cached after first access.
        """
        if "git" not in self._api_cache:
            from .git import GitAPI

            self._api_cache["git"] = GitAPI(self._engine.git)
        return self._api_cache["git"]

    @property
    def engram(self) -> EngramAPI:
        """Access biological memory system with emotional valence.

        Returns an EngramAPI instance providing methods for storing memories
        with valence and importance weighting, recalling relevant engrams
        based on queries and emotional context, applying Ebbinghaus decay
        curves, and providing feedback to reinforce or weaken memories. The
        instance is cached after first access.
        """
        if "engram" not in self._api_cache:
            from .engram import EngramAPI

            self._api_cache["engram"] = EngramAPI(self._engine.engram)
        return self._api_cache["engram"]

    @property
    def changelog(self) -> ChangelogAPI:
        """Access automated impact documentation and changelog.

        Returns a ChangelogAPI instance providing methods for retrieving
        recent changelog entries with impact analysis and generating detailed
        narratives for specific change records. The instance is cached after
        first access.
        """
        if "changelog" not in self._api_cache:
            from .changelog import ChangelogAPI

            self._api_cache["changelog"] = ChangelogAPI(self._engine.changelog)
        return self._api_cache["changelog"]

    @property
    def historian(self) -> HistorianAPI:
        """Access Git timeline and narrative analysis.

        Returns a HistorianAPI instance providing methods for querying commit
        history with natural language, tracking symbol evolution over time,
        analyzing file changes, and generating narratives about code
        development. The instance is cached after first access.
        """
        if "historian" not in self._api_cache:
            from .historian import HistorianAPI

            self._api_cache["historian"] = HistorianAPI(self._engine.historian)
        return self._api_cache["historian"]

    @property
    def github(self) -> GitHubAPI:
        """Access GitHub API for pull requests and authentication.

        Returns a GitHubAPI instance providing methods for creating pull
        requests, listing existing PRs, posting comments, managing GitHub App
        credentials in the OS keychain, and checking authentication status.
        The instance is cached after first access.
        """
        if "github" not in self._api_cache:
            from .github import GitHubAPI

            self._api_cache["github"] = GitHubAPI(self._engine.github)
        return self._api_cache["github"]

    @property
    def stats(self) -> StatsAPI:
        """Access usage statistics and telemetry tracking.

        Returns a StatsAPI instance providing methods for retrieving aggregated
        usage summaries, querying specific counters, browsing LLM call history,
        and resetting statistics. The instance is cached after first access.
        """
        if "stats" not in self._api_cache:
            from .stats import StatsAPI

            self._api_cache["stats"] = StatsAPI(self._engine.stats)
        return self._api_cache["stats"]

    @property
    def security(self) -> SecurityAPI:
        """Access role-based access control with admin-by-default semantics.

        Returns a SecurityAPI instance providing methods for checking
        permissions, assigning and removing roles, querying user roles and
        role permissions, and determining if a user has no explicit roles.
        The instance is cached after first access.
        """
        if "security" not in self._api_cache:
            from .security import SecurityAPI

            self._api_cache["security"] = SecurityAPI(self._engine.security)
        return self._api_cache["security"]

    @property
    def license(self) -> LicenseAPI:
        """Access license management and feature gates.

        Returns a LicenseAPI instance providing methods for checking license
        status and tier, activating licenses with keys, and deactivating the
        current license. The instance is cached after first access.
        """
        if "license" not in self._api_cache:
            from .license import LicenseAPI

            self._api_cache["license"] = LicenseAPI(self._engine.license)
        return self._api_cache["license"]

    @property
    def memory(self) -> MemoryAPI:
        """Access long-term memory indexing and retrieval.

        Returns a MemoryAPI instance providing methods for indexing content
        with priority and tags, searching memories by semantic similarity,
        retrieving memory statistics, and clearing all memories. The instance
        is cached after first access.
        """
        if "memory" not in self._api_cache:
            from .memory import MemoryAPI

            self._api_cache["memory"] = MemoryAPI(self._engine.memory)
        return self._api_cache["memory"]

    @property
    def swarm(self) -> SwarmAPI:
        """Access multi-agent swarm orchestration.

        Returns a SwarmAPI instance providing methods for spawning swarms with
        explicit agent declarations or legacy auto-assignment, querying swarm
        status, canceling running swarms, and streaming swarm events. The
        instance is cached after first access.
        """
        if "swarm" not in self._api_cache:
            from .swarm import SwarmAPI

            self._api_cache["swarm"] = SwarmAPI(self._engine.swarm)
        return self._api_cache["swarm"]
