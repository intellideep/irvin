"""Multi-agent swarm orchestration with tournament-based refinement."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional, Union

from ._json import safe_json_parse as _safe_json_parse
from .exceptions import IrvinValidationError

if TYPE_CHECKING:
    from irvin.irvin_core import AsyncJsonStream, SwarmTools


def _agent_spec_to_dict(agent: Union[AgentSpec, dict[str, Any]]) -> dict[str, Any]:
    """Normalize an agent specification into a plain dictionary.

    Accepts either an AgentSpec dataclass instance or a raw dictionary and
    returns a consistent mapping suitable for JSON serialization to the
    Rust orchestrator.
    """
    if isinstance(agent, dict):
        return agent

    result: dict[str, Any] = {
        "id": agent.id,
        "role": agent.role,
        "provider": agent.provider,
    }

    # Optional model
    if agent.model is not None:
        result["model"] = agent.model

    # Seeds (only if non-empty)
    if agent.seeds:
        result["seeds"] = agent.seeds

    # Provider configuration overrides
    if agent.api_key is not None:
        if isinstance(agent.api_key, str):
            # Plain string → wrap as SecretRef literal for Rust FFI
            result["api_key"] = {"type": "value", "value": agent.api_key}
        elif hasattr(agent.api_key, "to_dict"):
            # Secret object from irvin.agent
            result["api_key"] = agent.api_key.to_dict()
        else:
            # Already a dict with {"type": ..., "value": ...}
            result["api_key"] = agent.api_key

    if agent.base_url is not None:
        result["base_url"] = agent.base_url
    if agent.temperature is not None:
        result["temperature"] = agent.temperature
    if agent.top_p is not None:
        result["top_p"] = agent.top_p
    if agent.max_tokens is not None:
        result["max_tokens"] = agent.max_tokens
    if agent.stop:
        result["stop"] = agent.stop
    if agent.frequency_penalty is not None:
        result["frequency_penalty"] = agent.frequency_penalty
    if agent.presence_penalty is not None:
        result["presence_penalty"] = agent.presence_penalty
    if agent.seed is not None:
        result["seed"] = agent.seed
    if agent.thinking_budget_tokens is not None:
        result["thinking_budget_tokens"] = agent.thinking_budget_tokens
    if agent.enable_prompt_caching:
        result["enable_prompt_caching"] = agent.enable_prompt_caching

    # Custom endpoint configuration
    if agent.headers:
        result["headers"] = agent.headers
    if agent.method is not None:
        result["method"] = agent.method
    if agent.body_template is not None:
        result["body_template"] = agent.body_template
    if agent.content_type is not None:
        result["content_type"] = agent.content_type
    if agent.timeout_secs is not None:
        result["timeout_secs"] = agent.timeout_secs
    if agent.stream:
        result["stream"] = agent.stream

    # Sharing configuration (only include if non-default)
    if not agent.share_skills:
        result["share_skills"] = agent.share_skills
    if not agent.share_memory:
        result["share_memory"] = agent.share_memory
    if not agent.share_engrams:
        result["share_engrams"] = agent.share_engrams
    if agent.consolidate_on_finish:
        result["consolidate_on_finish"] = agent.consolidate_on_finish

    # SSM recurrent state
    if agent.ssm_recurrent:
        result["ssm_recurrent"] = agent.ssm_recurrent

    # Healer configuration
    if agent.verify_command is not None:
        result["verify_command"] = agent.verify_command
    if agent.healer_max_attempts is not None:
        result["healer_max_attempts"] = agent.healer_max_attempts
    if agent.healer_timeout_secs is not None:
        result["healer_timeout_secs"] = agent.healer_timeout_secs

    return result

def _judge_spec_to_dict(judge: Union[JudgeSpec, dict[str, Any]]) -> dict[str, Any]:
    """Normalize a judge specification into a plain dictionary."""
    if isinstance(judge, dict):
        return judge
    result: dict[str, Any] = {}
    if judge.provider is not None:
        result["provider"] = judge.provider
    result["max_rounds"] = judge.max_rounds
    result["use_llm_judge"] = judge.use_llm_judge
    result["top_k_for_refinement"] = judge.top_k_for_refinement
    return result


@dataclass
class AgentSpec:
    """Declaration of a single agent within a swarm.

    Each agent specifies its identity, role, LLM provider, optional model
    override, and code graph seeds for subgraph extraction. Additional
    provider configuration (api_key, base_url, sampling parameters) can be
    specified to override registry defaults.
    """

    id: str
    role: str
    provider: str
    model: Optional[str] = None
    seeds: list[str] = field(default_factory=list)
    # Provider configuration overrides
    api_key: Optional[Union[str, "Secret"]] = None
    base_url: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: list[str] = field(default_factory=list)
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    seed: Optional[int] = None
    thinking_budget_tokens: Optional[int] = None
    enable_prompt_caching: bool = False
    # Custom endpoint configuration
    headers: Optional[dict[str, str]] = None
    method: Optional[str] = None
    body_template: Optional[str] = None
    content_type: Optional[str] = None
    timeout_secs: Optional[int] = None
    stream: bool = False
    # Sharing configuration
    share_skills: bool = True
    share_memory: bool = True
    share_engrams: bool = True
    consolidate_on_finish: bool = False
    # SSM recurrent state
    ssm_recurrent: bool = False
    # Healer configuration
    verify_command: Optional[str] = None
    healer_max_attempts: Optional[int] = None
    healer_timeout_secs: Optional[int] = None

@dataclass
class JudgeSpec:
    """Configuration for the tournament judge that evaluates and refines agents.

    The judge runs cross-family blind evaluation when its provider differs
    from the competing agents. When use_llm_judge is enabled, the judge
    produces structured verdicts that feed into iterative refinement
    directives for the top-k candidates.
    """

    provider: Optional[str] = None
    max_rounds: int = 3
    use_llm_judge: bool = True
    top_k_for_refinement: int = 2


class SwarmAPI:
    """Multi-agent swarm orchestration with parallel and tournament modes.

    A swarm spawns multiple independent agents that each extract a subgraph
    from the code base, execute a plan in isolated Git worktrees, and produce
    a candidate solution. The orchestrator then either merges all candidates
    in parallel mode or runs a blind tournament with iterative refinement
    when a judge is configured.

    Events are emitted through an async stream that reports agent lifecycle
    transitions, progress updates, conflict detections, and final completion
    or failure. The swarm state is persisted in SQLite so it survives engine
    restarts and can be queried or cancelled at any time.
    """

    __slots__ = ("_swarm",)

    def __init__(self, swarm_tools: SwarmTools) -> None:
        self._swarm = swarm_tools

    async def orchestrate(
        self,
        goal: str,
        agents: list[Union[AgentSpec, dict[str, Any]]],
        judge: Optional[Union[JudgeSpec, dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Spawn a swarm with explicit agent declarations and an optional tournament judge.

        The goal parameter describes the task the swarm should accomplish.
        Each agent in the agents list is serialized and passed to the Rust
        orchestrator which creates isolated Git worktrees, assigns subgraphs,
        and starts parallel execution. When a judge is provided, the swarm
        runs in tournament mode with blind cross-family evaluation and
        iterative refinement directives for the top-k candidates.

        Returns a dictionary containing the swarm_id, initial status, and
        the goal. Use the events method to consume the live event stream
        or status to poll the persisted state.
        """
        if not goal or not goal.strip():
            raise IrvinValidationError("goal cannot be empty")
        if not agents:
            raise IrvinValidationError("at least one agent specification is required")

        normalized = [_agent_spec_to_dict(a) for a in agents]
        judge_json = None
        if judge is not None:
            judge_json = json.dumps(_judge_spec_to_dict(judge))

        result = await self._swarm.create_swarm_with_agents(
            goal,
            json.dumps(normalized),
            judge_json,
        )
        return _safe_json_parse(result, context="swarm orchestrate")

    async def orchestrate_legacy(
        self,
        goal: str,
        max_agents: Optional[int] = None,
    ) -> dict[str, Any]:
        """Spawn a swarm using automatic context assignment.

        This legacy entry point lets the ContextAssigner decide how many
        agents to create and which subgraph seeds each one receives based
        on keyword extraction from the goal. The max_agents parameter caps
        the number of parallel agents, defaulting to the number of available
        CPU cores when omitted.

        Use orchestrate with explicit AgentSpec declarations for
        production workloads where deterministic agent configuration
        is required.
        """
        if not goal or not goal.strip():
            raise IrvinValidationError("goal cannot be empty")
        if max_agents is not None and max_agents < 1:
            raise IrvinValidationError("max_agents must be at least 1")

        result = await self._swarm.create_swarm(goal, max_agents)
        return _safe_json_parse(result, context="swarm orchestrate_legacy")

    async def status(self, swarm_id: str) -> dict[str, Any]:
        """Query the persisted status of a swarm from SQLite.

        Returns a dictionary with swarm_id, goal, status, max_agents,
        created_at, completed_at, and an optional report_json containing
        the final merge and verification results. When the swarm_id does
        not exist in the store, the status field is set to not_found.
        """
        if not swarm_id or not swarm_id.strip():
            raise IrvinValidationError("swarm_id cannot be empty")

        result = await self._swarm.get_status(swarm_id)
        return _safe_json_parse(result, context="swarm status")

    async def cancel(self, swarm_id: str) -> dict[str, Any]:
        """Cancel a running swarm by signalling its CancellationToken.

        All active agents receive the cancellation signal and abort their
        current plan execution. The swarm record is updated to cancelled
        status in the SQLite store. Worktrees are released back to the pool.

        Returns a dictionary with swarm_id and a cancelled flag indicating
        whether the cancellation signal was successfully delivered.
        """
        if not swarm_id or not swarm_id.strip():
            raise IrvinValidationError("swarm_id cannot be empty")

        result = await self._swarm.cancel(swarm_id)
        return _safe_json_parse(result, context="swarm cancel")

    async def events(self, swarm_id: str) -> AsyncJsonStream:
        """Return an async iterator of live swarm events.

        The stream yields JSON-encoded event dictionaries as they are
        emitted by the Rust orchestrator. Event types include started,
        agent_started, agent_progress, agent_completed, agent_failed,
        conflict_detected, completed, and failed.

        Consume the stream with an async for loop. The stream terminates
        when the swarm reaches a terminal state (completed, failed, or
        cancelled) or when the broadcast channel closes.
        """
        if not swarm_id or not swarm_id.strip():
            raise IrvinValidationError("swarm_id cannot be empty")

        return await self._swarm.events(swarm_id)

    async def orchestrate_and_stream(
        self,
        goal: str,
        max_agents: Optional[int] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Spawn a swarm with legacy auto-assignment and stream parsed events.

        Convenience method that combines ``orchestrate_legacy`` and ``events``
        into a single async generator. Ideal for quick scripts, REPL sessions,
        and prototyping where you do not need explicit ``AgentSpec`` declarations.

        Under the hood this method:
          1. Calls ``orchestrate_legacy(goal, max_agents)`` to spawn the swarm
             using automatic keyword extraction and context assignment.
          2. Subscribes to the swarm's broadcast event channel.
          3. Yields each event as an already-parsed Python dictionary, so
             callers never need to call ``json.loads`` or ``safe_json_parse``.

        The stream terminates automatically when the swarm reaches a terminal
        state (``completed``, ``failed``, or ``cancelled``).

        **When to use this method:**
          - Prototyping in notebooks or REPL sessions.
          - One-off CLI scripts where agent composition does not matter.
          - Live dashboards that need minimal boilerplate.

        **When NOT to use this method:**
          - CI/CD pipelines — legacy auto-assignment is non-deterministic.
            Use ``orchestrate`` with explicit ``AgentSpec`` declarations instead.
          - Production workloads where reproducibility is required.
          - Scenarios where you need to attach a ``JudgeSpec`` for tournament
            mode (this method does not accept a judge parameter).

        Args:
            goal: Natural-language objective for the swarm. Must be non-empty.
            max_agents: Optional cap on parallel agents. When omitted, the
                orchestrator defaults to the number of available CPU cores
                (capped at 16). Must be at least ``1`` when provided.

        Yields:
            Parsed event dictionaries with a ``type`` field. Common types
            include ``started``, ``agent_started``, ``agent_progress``,
            ``agent_completed``, ``agent_failed``, ``conflict_detected``,
            ``completed``, and ``failed``.

        Raises:
            IrvinValidationError: If ``goal`` is empty or ``max_agents``
                is less than 1.
            IrvinSwarmError: If the orchestrator is not initialized, the
                Pro license is inactive, or the swarm fails to spawn.

        Example::

            async with irvin_session() as session:
                async for event in session.swarm.orchestrate_and_stream(
                    "Add user profile page", max_agents=3
                ):
                    print(event["type"], event.get("agent_id", ""))
                    if event["type"] in ("completed", "failed"):
                        break
        """
        result = await self.orchestrate_legacy(goal, max_agents)
        swarm_id = result["swarm_id"]
        stream = await self.events(swarm_id)
        async for raw in stream:
            yield _safe_json_parse(raw, context="swarm event")

    def pending_swarm_ids(self) -> list[str]:
        """Return the list of swarm IDs with active event receivers.

        These are swarms that have been created but whose event streams
        have not yet been fully consumed. Useful for monitoring and
        cleanup of orphaned swarm sessions.
        """
        result = self._swarm.pending_swarm_ids()
        parsed = _safe_json_parse(result, context="pending swarm ids")
        if isinstance(parsed, list):
            return parsed
        return []

    def is_available(self) -> bool:
        """Check whether the swarm orchestrator is initialized and licensed.

        Returns false when the Pro license is inactive, when the code
        graph is not available, or when the orchestrator failed to
        initialize during engine startup.
        """
        return bool(self._swarm.is_available())
