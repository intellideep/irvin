"""Autonomous loop execution API for iterative task completion.

This module provides the Loop operator for serial composition of an agent
with itself, analogous to nn.Sequential in PyTorch. A Loop wraps a single
Agent and executes it iteratively until the evaluation score reaches the
convergence threshold or the maximum iteration count is exhausted.

Each failed iteration is automatically routed through the same agent's
healer subsystem for self-correction. Multiple loops can be composed into
a LoopSet using the + operator, which executes them as a tournament with
optional cross-family judging.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Union

from ._json import safe_json_dict
from .exceptions import IrvinValidationError

if TYPE_CHECKING:
    from .agent import Agent, AgentResult, ExecutionReport, SwarmReport
else:
    from .agent import AgentResult, ExecutionReport, SwarmReport


class LoopRuntimeError(Exception):
    """Raised when a loop execution fails or is cancelled.

    This exception wraps errors from the Rust loop orchestrator,
    including agent execution failures, healer exhaustion, evaluation
    timeouts, and explicit cancellation by the user or budget tracker.
    """
    pass


@dataclass
class IterationSummary:
    """Summary of a single loop iteration with evaluation metrics.

    Each iteration produces a score from 0 to 100 based on verification
    results, semantic integrity, code coverage, and diff consistency.
    The integrity score ranges from 0.0 to 1.0 and measures how well
    the compressed context preserved the original semantic meaning.
    """

    iteration: int
    score: int
    integrity: float
    duration_secs: float
    files_changed: list[str] = field(default_factory=list)
    error: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IterationSummary:
        """Construct IterationSummary from a dictionary.

        Missing fields are filled with safe defaults: zero for numeric
        fields, empty list for files_changed, and None for error.
        """
        return cls(
            iteration=data.get("iteration", 0),
            score=data.get("score", 0),
            integrity=data.get("integrity", 0.0),
            duration_secs=data.get("duration_secs", 0.0),
            files_changed=data.get("files_changed", []),
            error=data.get("error"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "iteration": self.iteration,
            "score": self.score,
            "integrity": self.integrity,
            "duration_secs": self.duration_secs,
            "files_changed": list(self.files_changed),
            "error": self.error,
        }

    @property
    def is_successful(self) -> bool:
        """Check if this iteration completed without errors."""
        return self.error is None

    @property
    def total_files_changed(self) -> int:
        """Count of files modified during this iteration."""
        return len(self.files_changed)


@dataclass
class LoopReport(ExecutionReport):
    """Report from a loop execution with iteration-level detail.

    Contains the full history of iterations, the best score achieved,
    average integrity across all iterations, and a summary narrative.
    Inherits goal, success, duration, and agent results from ExecutionReport.

    Fields ``loop_id``, ``total_iterations``, ``files_changed``, and
    ``summary`` map directly to the Rust ``LoopReportDto`` struct.
    """

    agent_name: str = ""
    loop_id: str = ""
    iterations: list[IterationSummary] = field(default_factory=list)
    best_score: int = 0
    avg_integrity: float = 0.0
    total_iterations: int = 0
    files_changed: list[str] = field(default_factory=list)
    summary: str = ""
    kind: str = "loop"

    def __post_init__(self):
        """Calculate total_iterations from iterations list if not explicitly set."""
        if self.total_iterations == 0 and self.iterations:
            self.total_iterations = len(self.iterations)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoopReport:
        """Construct LoopReport from the completed event payload."""
        payload = data.get("data", data)
        payload = payload.get("report", payload)
        iterations_data = payload.get("iterations", [])
        iterations = [IterationSummary.from_dict(i) for i in iterations_data]
        agents_dict: dict[str, AgentResult] = {}
        agent_name = payload.get("agent_name", "")
        if agent_name:
            agents_dict[agent_name] = AgentResult(
                agent_name=agent_name,
                status="success" if payload.get("success", False) else "failed",
                duration_secs=payload.get("total_duration_secs", 0.0),
                tasks_completed=len(iterations),
                files_changed=payload.get("files_changed", []),
                error=None,
            )

        return cls(
            goal=payload.get("goal", ""),
            success=payload.get("success", False),
            kind="loop",
            agent_name=agent_name,
            loop_id=payload.get("loop_id", ""),
            iterations=iterations,
            best_score=payload.get("best_score", 0),
            avg_integrity=payload.get("avg_integrity", 0.0),
            total_iterations=payload.get("total_iterations", len(iterations)),
            files_changed=payload.get("files_changed", []),
            summary=payload.get("summary", ""),
            duration_secs=payload.get("total_duration_secs", 0.0),
            agents=agents_dict,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "goal": self.goal,
            "success": self.success,
            "kind": self.kind,
            "agent_name": self.agent_name,
            "loop_id": self.loop_id,
            "iterations": [i.to_dict() for i in self.iterations],
            "best_score": self.best_score,
            "avg_integrity": self.avg_integrity,
            "total_iterations": self.total_iterations,
            "files_changed": list(self.files_changed),
            "summary": self.summary,
            "duration_secs": self.duration_secs,
        }

    @property
    def successful_iterations(self) -> int:
        """Count of iterations that completed without errors."""
        return sum(1 for i in self.iterations if i.is_successful)

    @property
    def failed_iterations(self) -> int:
        """Count of iterations that produced errors."""
        return sum(1 for i in self.iterations if not i.is_successful)

    @property
    def converged(self) -> bool:
        """Check if the loop reached the success threshold."""
        return self.success and self.best_score > 0


class Loop:
    """Loop operator for serial composition of an agent with itself.

    Wraps a single Agent and executes it iteratively against a goal
    until the evaluation score reaches the convergence threshold or
    the maximum iteration count is exhausted. Each failed iteration
    is automatically routed through the same agent's healer subsystem
    for self-correction, using the agent's own LLM provider.

    The loop uses the agent's SSM recurrent state when enabled,
    allowing context to accumulate across iterations. Skill learning
    and engram consolidation can be triggered at the end of a
    successful loop to capture patterns for future reuse.

    Example usage demonstrates creating a loop from an agent with
    custom iteration limits and convergence thresholds, executing
    it against a goal, and composing multiple loops into a tournament.
    """

    __slots__ = (
        "_agent",
        "_max_iterations",
        "_threshold",
        "_timeout_secs",
        "_auto_commit",
        "_enable_learning",
        "_verify_command",
    )

    def __init__(
        self,
        agent: Agent,
        max_iterations: int = 100,
        threshold: int = 85,
        timeout_secs: int = 3600,
        auto_commit: bool = False,
        enable_learning: bool = True,
        verify_command: Optional[str] = None,
    ) -> None:
        """Initialize a Loop wrapping the given agent.

        The agent parameter must be a valid Agent instance bound to an
        active session. The max_iterations parameter must be at least 1.
        The threshold parameter must be between 0 and 100 inclusive.
        The timeout_secs parameter must be positive.

        Raises IrvinValidationError if any parameter is out of range
        or if the agent is None.
        """
        if agent is None:
            raise IrvinValidationError("agent cannot be None")

        if max_iterations < 1:
            raise IrvinValidationError("max_iterations must be at least 1")

        if not 0 <= threshold <= 100:
            raise IrvinValidationError("threshold must be between 0 and 100")

        if timeout_secs < 1:
            raise IrvinValidationError("timeout_secs must be positive")

        self._agent = agent
        self._max_iterations = max_iterations
        self._threshold = threshold
        self._timeout_secs = timeout_secs
        self._auto_commit = auto_commit
        self._enable_learning = enable_learning
        self._verify_command = verify_command

    @property
    def agent(self) -> Agent:
        """The wrapped agent instance."""
        return self._agent

    @property
    def max_iterations(self) -> int:
        """Maximum number of iterations before forced stop."""
        return self._max_iterations

    @property
    def threshold(self) -> int:
        """Score threshold for convergence (0-100)."""
        return self._threshold

    @property
    def timeout_secs(self) -> int:
        """Overall timeout in seconds."""
        return self._timeout_secs

    @property
    def auto_commit(self) -> bool:
        """Whether changes are auto-committed on success."""
        return self._auto_commit

    @property
    def enable_learning(self) -> bool:
        """Whether skill learning is enabled across iterations."""
        return self._enable_learning

    @property
    def verify_command(self) -> Optional[str]:
        """Custom verification command, or None for auto-detection."""
        return self._verify_command

    def _build_config(self) -> dict[str, Any]:
        """Build the loop configuration dictionary for the Rust orchestrator.

        The configuration includes iteration limits, evaluation thresholds,
        timeout settings, and agent-level flags for SSM recurrence, skill
        sharing, and post-loop consolidation.
        """
        config: dict[str, Any] = {
            "max_iterations": self._max_iterations,
            "evaluation_threshold": self._threshold,
            "timeout_seconds": self._timeout_secs,
            "auto_commit": self._auto_commit,
            "enable_learning": self._enable_learning,
            "agent_id": self._agent.name,
            "ssm_recurrent": self._agent.ssm_recurrent,
            "share_skills": self._agent.share_skills,
            "consolidate_on_finish": self._agent.consolidate_on_finish,
        }
        if self._verify_command:
            config["verify_command"] = self._verify_command
        return config

    async def run(self, goal: str) -> LoopReport:
        """Execute the loop and return the final report.

        The loop uses the agent's LLM provider for plan generation and
        code editing. Each failed iteration is routed through the same
        agent's healer automatically. The stream of loop events is
        consumed until a completed or failed event arrives.

        The goal parameter must be a non-empty string describing the
        task to accomplish. Raises IrvinValidationError if goal is
        empty. Raises LoopRuntimeError if the loop fails or is cancelled.
        """
        if not goal or not goal.strip():
            raise IrvinValidationError("goal cannot be empty")

        live = await self._agent._live_agent()
        config = self._build_config()
        stream = await live.as_loop(goal, json.dumps(config))

        async for ev in stream:
            data = safe_json_dict(ev, context="loop event")
            event_type = data.get("type")

            if event_type == "completed":
                report = LoopReport.from_dict(data)
                report.agent_name = self._agent.name
                await self._merge_metrics(report)
                return report

            if event_type in ("failed", "cancelled"):
                error_msg = data.get("data", {}).get("error", f"Loop {event_type}")
                raise LoopRuntimeError(error_msg)

        raise LoopRuntimeError("Loop terminated without completion event")

    async def _merge_metrics(self, report: LoopReport) -> None:
        """Merge loop report metrics into the agent's running totals.

        Increments the agent's run counter, accumulates SSM iteration
        count, and records success or failure based on whether the
        best score reached the convergence threshold.
        """
        async with self._agent._metrics_lock:
            self._agent._metrics.runs += 1
            self._agent._metrics.ssm_iterations += len(report.iterations)
            if report.best_score >= self._threshold:
                self._agent._metrics.successes += 1
            else:
                self._agent._metrics.failures += 1

    def __repr__(self) -> str:
        return (
            f"Loop(agent={self._agent.name!r}, "
            f"max_iterations={self._max_iterations}, "
            f"threshold={self._threshold})"
        )

    def __add__(self, other: Union[Loop, LoopSet]) -> LoopSet:
        """Compose loops using the + operator, returning a LoopSet.

        When two Loop instances are added together, they form a LoopSet
        that executes as a tournament with cross-family judging.
        """
        if isinstance(other, Loop):
            return LoopSet([self, other])
        if isinstance(other, LoopSet):
            return LoopSet([self] + list(other._loops))
        return NotImplemented


class LoopSet:
    """Collection of loops composed with the + operator and executed as a tournament.

    A LoopSet wraps multiple Loop instances and delegates execution to
    the swarm orchestrator in tournament mode. Each loop's underlying
    agent competes independently, and an optional judge agent evaluates
    the results using blind cross-family comparison.

    All agents in the set must share the same session. The session is
    taken from the first loop's agent.
    """

    __slots__ = ("_loops", "_judge", "_strategy", "_strategy_kwargs")

    def __init__(self, loops: list[Loop]) -> None:
        """Initialize a LoopSet from a list of Loop instances.

        Raises IrvinValidationError if the list is empty.
        """
        if not loops:
            raise IrvinValidationError("LoopSet requires at least one loop")
        self._loops: tuple[Loop, ...] = tuple(loops)
        self._judge: Optional[Agent] = None
        self._strategy: Optional[str] = None
        self._strategy_kwargs: dict[str, Any] = {}

    @property
    def loops(self) -> tuple[Loop, ...]:
        """Tuple of Loop instances in this set."""
        return self._loops

    @property
    def agents(self) -> list[Agent]:
        """List of underlying agents from all loops."""
        return [loop.agent for loop in self._loops]

    def __len__(self) -> int:
        return len(self._loops)

    def judged_by(self, judge: Agent) -> LoopSet:
        """Set the judge agent for blind tournament evaluation.

        The judge should use a different LLM provider family than the
        competing agents to ensure unbiased evaluation. Returns self
        for method chaining.
        """
        if judge is None:
            raise IrvinValidationError("judge cannot be None")
        self._judge = judge
        return self

    def with_strategy(self, strategy: str, **kwargs: Any) -> LoopSet:
        """Configure the swarm execution strategy.

        The strategy parameter selects the orchestration mode, such as
        tournament for competitive evaluation or parallel for independent
        execution. Additional keyword arguments are passed through to
        the swarm orchestrator. Returns self for method chaining.
        """
        if not strategy or not strategy.strip():
            raise IrvinValidationError("strategy cannot be empty")
        self._strategy = strategy
        self._strategy_kwargs = kwargs
        return self

    async def run(self, goal: str) -> SwarmReport:
        """Execute all loops as a tournament swarm and return the report.

        Each loop's underlying agent is composed into an AgentSet and
        executed through the swarm orchestrator. When a judge is configured,
        the tournament mode uses blind cross-family evaluation with
        iterative refinement directives.

        The goal parameter must be a non-empty string. Raises
        IrvinValidationError if goal is empty.
        """
        if not goal or not goal.strip():
            raise IrvinValidationError("goal cannot be empty")

        from .agent import AgentSet

        team = AgentSet(self.agents)

        if self._judge is not None:
            team = team.judged_by(self._judge)

        if self._strategy is not None:
            team = team.with_strategy(self._strategy, **self._strategy_kwargs)
        else:
            team = team.with_strategy("tournament", max_rounds=3)

        return await team.run(goal)

    def __add__(self, other: Union[Loop, LoopSet]) -> LoopSet:
        """Combine LoopSets using the + operator."""
        if isinstance(other, Loop):
            return LoopSet(list(self._loops) + [other])
        if isinstance(other, LoopSet):
            return LoopSet(list(self._loops) + list(other._loops))
        return NotImplemented

    def __repr__(self) -> str:
        agent_names = [loop.agent.name for loop in self._loops]
        return f"LoopSet({len(self._loops)} loops: {agent_names})"
