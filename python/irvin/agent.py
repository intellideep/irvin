"""Agent workflow API for Irvin.

An Agent carries its provider, credentials, model, memory namespace, and SSM
state. Workflows (run, heal, edit, consolidate, as_loop) live on the Agent.
Infrastructure tools (lsp, search, git, risk, sandbox, ...) live on the session.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional, Union

from ._json import safe_json_dict as _safe_json_loads, safe_json_parse

if TYPE_CHECKING:
    from irvin.api import IrvinSession
    from irvin.loops import Loop

_BT_UNQUOTED_REQUIRED = (
    "{{messages}}",
    "{{stream}}",
    "{{temperature}}",
    "{{max_tokens}}",
)


def _validate_body_template(template: str) -> None:
    """Mirror of Rust validate_custom_body_template from crates/irvin-engine.

    Fails fast at Agent construction so a bad template never reaches the wire.
    Raises AgentBuildError with the same message the Rust side would produce.
    """
    for name in _BT_UNQUOTED_REQUIRED:
        if f'"{name}"' in template:
            raise AgentBuildError(
                f"body_template must not quote {name}: use {name} unquoted "
                f"so it becomes a JSON array/number/boolean, not a string."
            )

    try:
        rendered = (
            template
            .replace("{{messages}}", "[]")
            .replace("{{model}}", "test-model")
            .replace("{{stream}}", "false")
            .replace("{{temperature}}", "0.0")
            .replace("{{max_tokens}}", "null")
            .replace("{{content_type}}", "application/json")
        )
        json.loads(rendered)
    except json.JSONDecodeError as e:
        raise AgentBuildError(
            f"body_template is not valid JSON after placeholder substitution: {e}. "
            f"Ensure {_BT_UNQUOTED_REQUIRED} are UNQUOTED and {{model}}, "
            f"{{content_type}} are placed INSIDE a string."
        ) from e


def _validate_endpoints(
    timeout_secs: Optional[int],
    method: Optional[str],
    body_template: Optional[str],
) -> tuple[Optional[int], Optional[str]]:
    """Validate and normalize endpoint override parameters.

    Rejects non-positive timeouts and HTTP methods outside GET, POST, PUT,
    DELETE and PATCH, and checks the body template for required placeholders.
    Returns the timeout together with the uppercased method or None.
    """
    if timeout_secs is not None and timeout_secs <= 0:
        raise AgentBuildError("timeout_secs must be > 0")

    normalized_method = None
    if method is not None:
        upper_method = method.upper()
        if upper_method not in ("GET", "POST", "PUT", "DELETE", "PATCH"):
            raise AgentBuildError(f"Invalid HTTP method: {method}")
        normalized_method = upper_method

    if body_template is not None:
        _validate_body_template(body_template)

    return timeout_secs, normalized_method


class Provider(Enum):
    """Supported LLM providers."""
    OpenAI = "openai"
    Anthropic = "anthropic"
    DeepSeek = "deepseek"
    OpenRouter = "openrouter"
    Qwen = "qwen"
    Ollama = "ollama"
    Gemini = "gemini"
    Custom = "custom"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.value == other
        if isinstance(other, Provider):
            return self.value == other.value
        return NotImplemented

    @classmethod
    def from_string(cls, s: str) -> Provider:
        """Match a case-insensitive provider name to its Provider enum value,
        raising ValueError when the name is not recognized."""
        s = s.lower().strip()
        for p in cls:
            if p.value == s:
                return p
        raise ValueError(f"Unknown provider: {s}")


@dataclass
class Secret:
    """Credential wrapper that resolves on the Rust side and never leaks in logs."""

    kind: str
    name_or_value: Optional[str] = None
    path: Optional[str] = None

    @classmethod
    def env(cls, name: str) -> Secret:
        """Create a secret from an environment variable."""
        return cls(kind="env", name_or_value=name)

    @classmethod
    def literal(cls, value: str) -> Secret:
        """Create a secret from a literal value."""
        return cls(kind="literal", name_or_value=value)

    @classmethod
    def keyring(cls, name: str) -> Secret:
        """Create a secret from the OS keyring."""
        return cls(kind="keyring", name_or_value=name)

    @classmethod
    def path(cls, path: str) -> Secret:
        """Create a secret from a file path."""
        return cls(kind="path", path=os.path.expanduser(path))

    def __repr__(self) -> str:
        if self.kind == "literal":
            return "Secret.literal(***)"
        if self.kind == "env":
            return f"Secret.env({self.name_or_value!r})"
        if self.kind == "keyring":
            return f"Secret.keyring({self.name_or_value!r})"
        if self.kind == "path":
            return f"Secret.path({self.path!r})"
        return f"Secret(kind={self.kind!r})"

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "env":
            return {"type": "env", "value": self.name_or_value}
        if self.kind == "literal":
            return {"type": "value", "value": self.name_or_value}
        if self.kind == "keyring":
            return {"type": "config", "value": self.name_or_value}
        if self.kind == "path":
            return self._resolved_dict()
        return {"type": "value", "value": ""}

    def _resolved_dict(self) -> dict[str, Any]:
        if self.kind != "path":
            return self.to_dict()
        resolved = os.path.expanduser(self.path or "")
        try:
            with open(resolved, "r", encoding="utf-8") as f:
                return {"type": "value", "value": f.read().strip()}
        except OSError as e:
            raise AgentBuildError(f"Failed to read secret from '{resolved}': {e}") from e

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Secret:
        kind = data.get("kind") or data.get("type")
        if kind == "env":
            return cls(kind="env", name_or_value=data.get("value", data.get("name")))
        if kind in ("keyring", "config"):
            return cls(kind="keyring", name_or_value=data.get("value", data.get("name")))
        if kind in ("literal", "value"):
            return cls(kind="literal", name_or_value=data.get("value", data.get("name")))
        if kind == "path":
            return cls(kind="path", path=data.get("path"))
        raise ValueError(f"Unknown secret type: {kind!r}")

    @classmethod
    def from_any(cls, value: Union[Secret, str, None]) -> Optional[Secret]:
        """Coerce a Secret, plain string or None into a Secret, turning strings
        into literal secrets and raising TypeError for anything else."""
        if value is None:
            return None
        if isinstance(value, Secret):
            return value
        if isinstance(value, str):
            return cls.literal(value)
        raise TypeError(f"Cannot convert {type(value)} to Secret")


@dataclass
class AgentMetrics:
    """Runtime metrics for an agent's execution history."""
    runs: int = 0
    llm_calls: int = 0
    successes: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    ssm_iterations: int = 0
    last_run_at: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to dictionary for JSON serialization."""
        return {
            "runs": self.runs,
            "llm_calls": self.llm_calls,
            "successes": self.successes,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "latency_p50_ms": self.latency_p50_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "ssm_iterations": self.ssm_iterations,
            "last_run_at": self.last_run_at,
        }


@dataclass
class AgentResult:
    """Result from an agent execution."""
    agent_name: str
    status: str
    duration_secs: float
    tasks_completed: int
    text: str = ""
    files_changed: list[str] = field(default_factory=list)
    error: Optional[str] = None
    metrics: AgentMetrics = field(default_factory=AgentMetrics)
    files_changed_count: int = 0
    lines_added_count: int = 0
    lines_removed_count: int = 0
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    llm_calls: int = 0
    model: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AgentResult:
        """Build an AgentResult from a parsed JSON response dictionary."""
        metrics_data = d.get("metrics", {})
        metrics = AgentMetrics(
            runs=metrics_data.get("runs", 0),
            llm_calls=metrics_data.get("llm_calls", metrics_data.get("calls", 0)),
            successes=metrics_data.get("successes", 0),
            failures=metrics_data.get("failures", 0),
            prompt_tokens=metrics_data.get("prompt_tokens", 0),
            completion_tokens=metrics_data.get("completion_tokens", 0),
            cost_usd=metrics_data.get("cost_usd", 0.0),
            latency_p50_ms=metrics_data.get("latency_p50_ms", 0.0),
            latency_p95_ms=metrics_data.get("latency_p95_ms", 0.0),
            ssm_iterations=metrics_data.get("ssm_iterations", 0),
            last_run_at=metrics_data.get("last_run_at"),
        )
        return cls(
            agent_name=d.get("agent_id", d.get("agent_name", "")),
            status=d.get("status", "unknown"),
            duration_secs=d.get("duration_secs", 0.0),
            tasks_completed=d.get("tasks_completed", 0),
            files_changed=d.get("files_changed", []),
            error=d.get("error"),
            metrics=metrics,
            files_changed_count=d.get("files_changed_count", 0),
            lines_added_count=d.get("lines_added_count", 0),
            lines_removed_count=d.get("lines_removed_count", 0),
            cost_usd=d.get("cost_usd", 0.0),
            tokens_in=d.get("tokens_in", 0),
            tokens_out=d.get("tokens_out", 0),
            cache_read_tokens=d.get("cache_read_tokens", 0),
            cache_write_tokens=d.get("cache_write_tokens", 0),
            llm_calls=d.get("llm_calls", 0),
            model=d.get("model"),
            text=d.get("text", ""),
        )


@dataclass
class ExecutionReport:
    """Report from execution of agents or swarms."""
    goal: str = ""
    success: bool = False
    kind: str = ""
    agents: dict[str, AgentResult] = field(default_factory=dict)
    duration_secs: float = 0.0


@dataclass
class SwarmReport(ExecutionReport):
    """Report from swarm execution with tournament results."""
    winner: Optional[str] = None
    merge_summary: dict[str, Any] = field(default_factory=dict)
    committed_branch: Optional[str] = None
    kind: str = field(default="swarm")
    swarm_id: str = ""
    summary: str = ""
    verification_passed: bool = False
    fix_attempts: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SwarmReport:
        """Build a SwarmReport from a parsed JSON response dictionary."""
        agents_raw = d.get("agents", [])
        agents: dict[str, AgentResult] = {}
        if isinstance(agents_raw, list):
            for a in agents_raw:
                r = AgentResult.from_dict(a)
                agents[r.agent_name] = r
        elif isinstance(agents_raw, dict):
            for name, a in agents_raw.items():
                agents[name] = AgentResult.from_dict(a)
        return cls(
            goal=d.get("goal", ""),
            success=d.get("success", False),
            winner=d.get("winner"),
            agents=agents,
            merge_summary=d.get("merge_summary", d.get("merge", {})),
            committed_branch=d.get("committed_branch"),
            duration_secs=d.get("duration_secs", d.get("total_duration_secs", 0.0)),
            swarm_id=d.get("swarm_id", ""),
            summary=d.get("summary", ""),
            verification_passed=d.get("verification_passed", False),
            fix_attempts=d.get("fix_attempts", 0),
        )


class AgentMemoryView:
    """Agent-scoped view of the memory indexer.

    Every read and write is transparently filtered by the owning agent's id,
    so different agents never see each other's memories.

    Obtain via await agent.memory() and reuse the returned object.
    """

    __slots__ = ("_live",)

    def __init__(self, live: Any) -> None:
        self._live = live

    async def index(
        self,
        content: str,
        priority: str = "normal",
        tags: Optional[list[str]] = None,
    ) -> bool:
        """Store content in the agent-scoped memory with a priority level and optional tags, returning True on success."""
        return await self._live.memory_index(content, priority, tags)

    async def search(
        self,
        query: str,
        top_k: int = 10,
        file_path: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Search the agent-scoped memory and return up to top_k matching entries, optionally filtered by file path."""
        raw = await self._live.memory_search(query, top_k, file_path)
        return [safe_json_parse(item) for item in raw]


class AgentEngramView:
    """Agent-scoped view of the engram store.

    Storage and recall are filtered by the owning agent's id.

    Obtain via await agent.engram() and reuse the returned object.
    """

    __slots__ = ("_live",)

    def __init__(self, live: Any) -> None:
        self._live = live

    async def store(
        self,
        content: str,
        valence: float = 0.0,
        importance: float = 0.5,
        tags: Optional[list[str]] = None,
    ) -> str:
        """Store content in the agent-scoped engram system with emotional valence and biological importance, returning the new engram id."""
        return await self._live.engram_store(content, valence, importance, tags)

    async def recall(
        self,
        query: str,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Recall up to top_k agent-scoped engrams matching the query, returned with their metadata."""
        raw = await self._live.engram_recall(query, top_k)
        return _safe_json_loads(raw)


class AgentBuildError(Exception):
    """Raised when an Agent cannot be constructed."""
    pass


class Agent:
    """An LLM agent bound to a session.

    The Agent owns its provider, credentials, model, seeds, memory namespace,
    and SSM hidden state. Workflows (run, heal, edit, consolidate, as_loop)
    are methods on the Agent. Infrastructure tools live on the session.

    The memory and engram properties are async methods. Await once and reuse
    the returned wrapper object.

    Example::

        async with irvin_session(workspace=".") as session:
            fixer = Agent(
                session=session,
                provider=Provider.OpenAI,
                api_key=Secret.env("OPENAI_KEY"),
                model="gpt-4o-mini",
                role="backend",
                seeds=["auth", "token"],
                name="fixer",
            )
            report = await fixer.run("Refactor auth module")
    """

    _global_counter: int = 0

    __slots__ = (
        "_session", "_provider", "_api_key", "_model", "_role", "_seeds",
        "_temperature", "_top_p", "_max_tokens", "_stop", "_frequency_penalty",
        "_presence_penalty", "_seed", "_thinking_budget_tokens",
        "_enable_prompt_caching", "_base_url", "_share_memory", "_share_engrams",
        "_ssm_recurrent", "_share_skills", "_consolidate_on_finish", "_budget_usd",
        "_headers", "_method", "_body_template", "_content_type",
        "_timeout_secs", "_stream", "_name", "_metrics", "_metrics_lock",
        "_live", "_memory_view", "_engram_view",
        "_verify_command", "_healer_max_attempts", "_healer_timeout_secs",
    )

    def __init__(
        self,
        session: IrvinSession,
        provider: Union[Provider, str],
        api_key: Optional[Union[Secret, str]] = None,
        model: Optional[str] = None,
        role: str = "generic",
        seeds: Optional[list[str]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[list[str]] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        thinking_budget_tokens: Optional[int] = None,
        enable_prompt_caching: bool = False,
        name: Optional[str] = None,
        base_url: Optional[str] = None,
        share_memory: bool = True,
        share_engrams: bool = True,
        ssm_recurrent: bool = False,
        share_skills: bool = True,
        consolidate_on_finish: bool = False,
        budget_usd: Optional[float] = None,
        headers: Optional[dict[str, str]] = None,
        method: Optional[str] = None,
        body_template: Optional[str] = None,
        content_type: Optional[str] = None,
        timeout_secs: Optional[int] = None,
        stream: bool = False,
        verify_command: Optional[str] = None,
        healer_max_attempts: Optional[int] = None,
        healer_timeout_secs: Optional[int] = None,
    ) -> None:
        """Initialize an Agent bound to a session with its provider and options.

        The session must be an active IrvinSession and the provider may be a
        Provider enum member or a string. Sampling options are validated when
        supplied: temperature must lie between 0.0 and 2.0, and both
        frequency_penalty and presence_penalty must lie between -2.0 and 2.0.
        A missing name is auto-generated from the provider and a counter.
        Raises TypeError when the session is None and AgentBuildError when any
        validation fails.
        """
        if session is None:
            raise TypeError("Agent requires an active IrvinSession")
        if isinstance(provider, str):
            provider = Provider.from_string(provider)

        if temperature is not None and not 0.0 <= temperature <= 2.0:
            raise AgentBuildError("temperature must be between 0.0 and 2.0")
        if frequency_penalty is not None and not -2.0 <= frequency_penalty <= 2.0:
            raise AgentBuildError("frequency_penalty must be between -2.0 and 2.0")
        if presence_penalty is not None and not -2.0 <= presence_penalty <= 2.0:
            raise AgentBuildError("presence_penalty must be between -2.0 and 2.0")

        if provider is Provider.Custom and not base_url:
            raise AgentBuildError(
                "Provider.Custom requires base_url= to be set "
                "(full URL, e.g. 'https://gw.internal/v1/chat')."
            )

        timeout_secs, normalized_method = _validate_endpoints(
            timeout_secs, method, body_template
        )

        self._session = session
        self._provider = provider
        self._api_key = Secret.from_any(api_key)
        self._model = model
        self._role = role
        self._seeds = list(seeds) if seeds else []
        self._temperature = temperature
        self._top_p = top_p
        self._max_tokens = max_tokens
        self._stop = list(stop) if stop else []
        self._frequency_penalty = frequency_penalty
        self._presence_penalty = presence_penalty
        self._seed = seed
        self._thinking_budget_tokens = thinking_budget_tokens
        self._enable_prompt_caching = enable_prompt_caching
        self._base_url = base_url
        self._share_memory = share_memory
        self._share_engrams = share_engrams
        self._ssm_recurrent = ssm_recurrent
        self._share_skills = share_skills
        self._consolidate_on_finish = consolidate_on_finish
        self._budget_usd = budget_usd
        self._headers = dict(headers) if headers else None
        self._method = normalized_method
        self._body_template = body_template
        self._content_type = content_type
        self._timeout_secs = timeout_secs
        self._stream = stream
        self._verify_command = verify_command
        self._healer_max_attempts = healer_max_attempts
        self._healer_timeout_secs = healer_timeout_secs

        if name is None:
            self._name = f"{provider.value}_{Agent._global_counter}"
            Agent._global_counter += 1
        else:
            self._name = name

        self._metrics = AgentMetrics()
        self._metrics_lock = asyncio.Lock()
        self._live: Any = None
        self._memory_view: Optional[AgentMemoryView] = None
        self._engram_view: Optional[AgentEngramView] = None

    @property
    def name(self) -> str:
        """Agent identifier."""
        return self._name

    @property
    def provider(self) -> Provider:
        """LLM provider configuration."""
        return self._provider

    @property
    def model(self) -> Optional[str]:
        """Model identifier."""
        return self._model

    @property
    def role(self) -> str:
        """Agent role for context."""
        return self._role

    @property
    def seeds(self) -> list[str]:
        """Seed symbols for code graph extraction."""
        return list(self._seeds)

    @property
    def temperature(self) -> Optional[float]:
        """Sampling temperature."""
        return self._temperature

    @property
    def top_p(self) -> Optional[float]:
        """Nucleus sampling parameter."""
        return self._top_p

    @property
    def max_tokens(self) -> Optional[int]:
        """Maximum tokens in response."""
        return self._max_tokens

    @property
    def base_url(self) -> Optional[str]:
        """Custom API base URL."""
        return self._base_url

    @property
    def share_memory(self) -> bool:
        """Whether memory is shared with other agents."""
        return self._share_memory

    @property
    def share_engrams(self) -> bool:
        """Whether engrams are shared with other agents."""
        return self._share_engrams

    @property
    def ssm_recurrent(self) -> bool:
        """Whether SSM recurrent state is enabled."""
        return self._ssm_recurrent

    @property
    def share_skills(self) -> bool:
        """Whether learned skills are shared with other agents."""
        return self._share_skills

    @property
    def consolidate_on_finish(self) -> bool:
        """Whether to run engram consolidation after completion."""
        return self._consolidate_on_finish

    @property
    def budget_usd(self) -> Optional[float]:
        """Maximum cost in USD."""
        return self._budget_usd

    @property
    def stop(self) -> list[str]:
        """Stop sequences."""
        return list(self._stop)

    @property
    def frequency_penalty(self) -> Optional[float]:
        """Frequency penalty."""
        return self._frequency_penalty

    @property
    def presence_penalty(self) -> Optional[float]:
        """Presence penalty."""
        return self._presence_penalty

    @property
    def seed(self) -> Optional[int]:
        """Random seed for deterministic output."""
        return self._seed

    @property
    def thinking_budget_tokens(self) -> Optional[int]:
        """Token budget for reasoning (Anthropic)."""
        return self._thinking_budget_tokens

    @property
    def enable_prompt_caching(self) -> bool:
        """Whether prompt caching is enabled."""
        return self._enable_prompt_caching

    @property
    def session(self) -> IrvinSession:
        """Parent session."""
        return self._session

    async def memory(self) -> AgentMemoryView:
        """Agent-scoped memory view. Await once, reuse the returned object."""
        if self._memory_view is None:
            live = await self._live_agent()
            self._memory_view = AgentMemoryView(live)
        return self._memory_view

    async def engram(self) -> AgentEngramView:
        """Agent-scoped engram view. Await once, reuse the returned object."""
        if self._engram_view is None:
            live = await self._live_agent()
            self._engram_view = AgentEngramView(live)
        return self._engram_view

    def metrics(self) -> AgentMetrics:
        """Current runtime metrics."""
        return self._metrics

    async def reset_metrics(self) -> None:
        """Reset all metrics to zero."""
        async with self._metrics_lock:
            self._metrics = AgentMetrics()

    async def _live_agent(self) -> Any:
        """Materialize the Rust agent on first access."""
        if self._live is None:
            spec = json.dumps(self.to_spec())
            self._live = await self._session._engine.materialize_agent(spec)
        return self._live

    def _build_spec_base(self, include_role_and_sharing: bool = True) -> dict[str, Any]:
        """Assemble the base specification dictionary for Rust materialization, optionally including role and sharing configuration."""
        spec: dict[str, Any] = {
            "id": self._name,
            "provider_id": self._provider.value,
            "model": self._model,
            "base_url": self._base_url,
            "temperature": self._temperature,
            "top_p": self._top_p,
            "max_tokens": self._max_tokens,
            "stop": self._stop,
            "frequency_penalty": self._frequency_penalty,
            "presence_penalty": self._presence_penalty,
            "seed": self._seed,
            "thinking_budget_tokens": self._thinking_budget_tokens,
            "enable_prompt_caching": self._enable_prompt_caching,
            "verify_command": self._verify_command,
            "healer_max_attempts": self._healer_max_attempts,
            "healer_timeout_secs": self._healer_timeout_secs,
        }

        if include_role_and_sharing:
            spec.update({
                "role": self._role,
                "seeds": self._seeds,
                "share_skills": self._share_skills,
                "share_memory": self._share_memory,
                "share_engrams": self._share_engrams,
                "consolidate_on_finish": self._consolidate_on_finish,
                "ssm_recurrent": self._ssm_recurrent,
                "budget_usd": self._budget_usd,
            })

        if self._api_key is not None:
            spec["api_key"] = self._api_key.to_dict()

        # Endpoint overrides
        if self._headers is not None:
            spec["headers"] = self._headers
        if self._method is not None:
            spec["method"] = self._method
        if self._body_template is not None:
            spec["body_template"] = self._body_template
        if self._content_type is not None:
            spec["content_type"] = self._content_type
        if self._timeout_secs is not None:
            spec["timeout_secs"] = self._timeout_secs
        if self._stream:
            spec["stream"] = True

        return spec

    def to_spec(self) -> dict[str, Any]:
        """Return the complete agent specification dictionary used for Rust agent materialization."""
        return self._build_spec_base(include_role_and_sharing=True)

    def to_judge_spec(self) -> dict[str, Any]:
        """Return the judge specification, which excludes role, seeds, and sharing configuration."""
        return self._build_spec_base(include_role_and_sharing=False)

    def clone_with(self, **kwargs: Any) -> Agent:
        """Create a copy of this agent with any constructor parameter overridden via keyword arguments."""
        defaults = {
            "session": self._session,
            "provider": self._provider,
            "api_key": self._api_key,
            "model": self._model,
            "role": self._role,
            "seeds": self._seeds,
            "temperature": self._temperature,
            "top_p": self._top_p,
            "max_tokens": self._max_tokens,
            "stop": self._stop,
            "frequency_penalty": self._frequency_penalty,
            "presence_penalty": self._presence_penalty,
            "seed": self._seed,
            "thinking_budget_tokens": self._thinking_budget_tokens,
            "enable_prompt_caching": self._enable_prompt_caching,
            "name": self._name,
            "base_url": self._base_url,
            "share_memory": self._share_memory,
            "share_engrams": self._share_engrams,
            "ssm_recurrent": self._ssm_recurrent,
            "share_skills": self._share_skills,
            "consolidate_on_finish": self._consolidate_on_finish,
            "budget_usd": self._budget_usd,
            "headers": self._headers,
            "method": self._method,
            "body_template": self._body_template,
            "content_type": self._content_type,
            "timeout_secs": self._timeout_secs,
            "stream": self._stream,
            "verify_command": self._verify_command,
            "healer_max_attempts": self._healer_max_attempts,
            "healer_timeout_secs": self._healer_timeout_secs,
        }
        defaults.update(kwargs)
        return Agent(**defaults)

    def with_role(self, role: str) -> Agent:
        """Return a copy of this agent with a different role identifier."""
        return self.clone_with(role=role)

    def with_seeds(self, seeds: list[str]) -> Agent:
        """Return a copy of this agent with a new list of seed symbols."""
        return self.clone_with(seeds=seeds)

    async def run(
        self,
        goal: str,
        timeout_secs: Optional[float] = None,
    ) -> AgentResult:
        """Execute a plan for the given goal using this agent's LLM.

        Runs the planner and executor against the goal, honouring an optional
        timeout in seconds that defaults to 600. Returns an AgentResult carrying
        status, duration, task count, cost and any error, and folds the run into
        the agent's metrics under its lock.
        """

        live = await self._live_agent()
        start_time = time.time()
        raw = await live.run(goal, timeout_secs)
        duration = time.time() - start_time
        data = _safe_json_loads(raw)
        result = AgentResult(
            agent_name=self._name,
            status="success",
            duration_secs=duration,
            tasks_completed=1,
            text=data.get("text", ""),
            cost_usd=data.get("cost_usd", 0.0),
            tokens_in=data.get("tokens_in", 0),
            tokens_out=data.get("tokens_out", 0),
            cache_read_tokens=data.get("cache_read_tokens", 0),
            cache_write_tokens=data.get("cache_write_tokens", 0),
            llm_calls=data.get("llm_calls", 0),
            model=data.get("model"),
        )
        async with self._metrics_lock:
            self._metrics.runs += 1
            self._metrics.llm_calls += result.llm_calls
            self._metrics.prompt_tokens += result.tokens_in
            self._metrics.completion_tokens += result.tokens_out
            self._metrics.cost_usd += result.cost_usd
            self._metrics.successes += 1
            self._metrics.last_run_at = time.time()
        return result

    async def heal(
        self,
        error_message: str,
        verify_command: Optional[str] = None,
        max_attempts: Optional[int] = None,
        timeout_secs: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Diagnose and fix an error using the full healer loop.

        Passes the error text or stacktrace to the healer, optionally verifying
        each attempt with a shell command such as "cargo test" or "pytest -q".
        When verify_command is omitted the engine detects the project layout and
        falls back to the healer subsystem configuration. max_attempts bounds the
        retries per failure, timeout_secs defaults to 300, and reusing a
        session_id resumes from the last recorded attempt. Returns a dict with
        resolved, attempts_made, total_duration_ms, final_diff, summary,
        llm_cost_usd, tokens_in, tokens_out and llm_calls, merging those
        figures into metrics.
        """
        live = await self._live_agent()
        raw = await live.heal(
            error_message,
            verify_command,
            max_attempts,
            timeout_secs,
            session_id,
        )
        data = _safe_json_loads(raw)

        async with self._metrics_lock:
            self._metrics.runs += 1
            self._metrics.llm_calls += data.get("llm_calls", 0)
            self._metrics.cost_usd += data.get("llm_cost_usd", data.get("cost_usd", 0.0))
            self._metrics.prompt_tokens += data.get("tokens_in", 0)
            self._metrics.completion_tokens += data.get("tokens_out", 0)

        return data

    async def cancel(self) -> bool:
        """Cancel the currently running operation on this agent.

        Returns True when a running operation was cancelled and False when the
        agent is idle.
        """
        if self._live is None:
            return False
        return await self._live.cancel()

    async def edit(self, file_path: str, old_text: str, new_text: str) -> dict[str, Any]:
        """Apply a text replacement to a file using this agent's identity.

        Locates old_text within the file at file_path, a path relative to the
        workspace root, and substitutes new_text. Returns a dict with file_path
        and success set to True when the edit was applied.
        """
        live = await self._live_agent()
        raw = await live.edit(file_path, old_text, new_text)
        return _safe_json_loads(raw)

    async def consolidate(self) -> dict[str, Any]:
        """Run an Engram consolidation cycle scoped to this agent.

        Returns a dict with episodic_processed, semantic_created, decayed,
        pruned and related counters.
        """
        live = await self._live_agent()
        raw = await live.consolidate()
        return _safe_json_loads(raw)

    def as_loop(
        self,
        max_iterations: int = 100,
        threshold: int = 85,
        timeout_secs: int = 3600,
        auto_commit: bool = False,
        enable_learning: bool = True,
        verify_command: Optional[str] = None,
    ) -> Loop:
        """Create a Loop that runs this agent iteratively against a goal.

        Builds a Loop bound to this agent with the given iteration limit,
        convergence threshold from 0 to 100, timeout in seconds, optional
        auto-commit on success, skill learning toggle and custom verification
        command. Returns the Loop instance ready to run or compose with +.
        """
        from .loops import Loop

        return Loop(
            agent=self,
            max_iterations=max_iterations,
            threshold=threshold,
            timeout_secs=timeout_secs,
            auto_commit=auto_commit,
            enable_learning=enable_learning,
            verify_command=verify_command,
        )

    def __add__(self, other: Union[Agent, AgentSet]) -> AgentSet:
        """Compose this agent with another agent or set using the + operator.

        Returns a new AgentSet containing both operands.
        """
        if isinstance(other, Agent):
            return AgentSet([self, other])
        if isinstance(other, AgentSet):
            return AgentSet([self] + list(other._agents))
        return NotImplemented

    def __repr__(self) -> str:
        return (
            f"Agent(name={self._name!r}, provider={self._provider.value!r}, "
            f"model={self._model!r}, role={self._role!r})"
        )


class AgentSet:
    """Immutable set of agents composed with + operator.

    All agents in a set must share the same session. The session is taken from
    the first agent; adding an agent from a different session raises at run time.
    """

    __slots__ = ("_agents", "_judge", "_strategy", "_strategy_kwargs")

    def __init__(self, agents: list[Agent]) -> None:
        """Build an immutable set from a non-empty list of Agent instances.

        Raises ValueError when the list is empty because a set without agents
        cannot run.
        """
        if not agents:
            raise ValueError("AgentSet requires at least one agent")
        self._agents = tuple(agents)
        self._judge: Optional[Agent] = None
        self._strategy: Optional[str] = None
        self._strategy_kwargs: dict[str, Any] = {}

    @property
    def agents(self) -> tuple[Agent, ...]:
        """Tuple of agents in this set."""
        return self._agents

    def __add__(self, other: Union[Agent, AgentSet]) -> AgentSet:
        """Return a new AgentSet combining this set's agents with another
        agent or set added through the + operator."""
        if isinstance(other, Agent):
            return AgentSet(list(self._agents) + [other])
        if isinstance(other, AgentSet):
            return AgentSet(list(self._agents) + list(other._agents))
        return NotImplemented

    def __len__(self) -> int:
        """Number of agents in this set."""
        return len(self._agents)

    def judged_by(self, judge: Agent) -> AgentSet:
        """Attach a judge agent for tournament evaluation and return self so
        calls can be chained."""
        self._judge = judge
        return self

    def with_strategy(self, strategy: str, **kwargs: Any) -> AgentSet:
        """Choose the swarm execution strategy such as tournament or parallel,
        forwarding any extra keyword arguments to the orchestrator. Returns
        self for method chaining."""
        self._strategy = strategy
        self._strategy_kwargs = kwargs
        return self

    async def run(self, goal: str) -> SwarmReport:
        """Execute every agent in the set against the goal as a swarm and
        stream events until completion, returning the final SwarmReport.

        Raises ValueError when agents or the judge belong to different
        sessions and SwarmRuntimeError when execution fails or ends without a
        completion event.
        """
        first = self._agents[0]
        session = first._session

        for a in self._agents[1:]:
            if a._session is not session:
                raise ValueError(
                    f"Agent '{a.name}' belongs to a different session than '{first.name}'"
                )

        if self._judge is not None and self._judge._session is not session:
            raise ValueError("Judge agent belongs to a different session")

        specs = [a.to_spec() for a in self._agents]
        judge_spec = self._judge.to_judge_spec() if self._judge else None
        effective_strategy = self._strategy or ("tournament" if self._judge else "parallel")

        raw = await session._engine.swarm.create_swarm_with_agents(
            goal,
            json.dumps(specs),
            json.dumps(judge_spec) if judge_spec else None,
            json.dumps({"strategy": effective_strategy, **self._strategy_kwargs}),
        )
        swarm_id = _safe_json_loads(raw)["swarm_id"]
        stream = await session._engine.swarm.events(swarm_id)

        async for ev in stream:
            data = _safe_json_loads(ev)
            if data.get("type") == "completed":
                report = SwarmReport.from_dict(data)
                await self._merge_metrics(report)
                return report
            if data.get("type") == "failed":
                raise SwarmRuntimeError(data.get("error", "Swarm failed"))

        raise SwarmRuntimeError("Swarm terminated without completion event")

    async def stream(self, goal: str) -> AsyncIterator[dict[str, Any]]:
        """Execute the swarm for the given goal and yield each event dictionary as it occurs, raising SwarmRuntimeError when execution fails or ends without a completion event."""
        first = self._agents[0]
        session = first._session

        specs = [a.to_spec() for a in self._agents]
        judge_spec = self._judge.to_judge_spec() if self._judge else None
        effective_strategy = self._strategy or ("tournament" if self._judge else "parallel")

        raw = await session._engine.swarm.create_swarm_with_agents(
            goal,
            json.dumps(specs),
            json.dumps(judge_spec) if judge_spec else None,
            json.dumps({"strategy": effective_strategy, **self._strategy_kwargs}),
        )
        swarm_id = _safe_json_loads(raw)["swarm_id"]
        stream = await session._engine.swarm.events(swarm_id)

        async for ev in stream:
            data = _safe_json_loads(ev)
            yield data
            if data.get("type") == "completed":
                report = SwarmReport.from_dict(data)
                await self._merge_metrics(report)
                break
            if data.get("type") == "failed":
                raise SwarmRuntimeError(data.get("error", "Swarm failed"))

    async def _merge_metrics(self, report: SwarmReport) -> None:
        """Merge the per-agent results of a swarm report into each agent's own metrics under its lock."""
        for agent in self._agents:
            result = report.agents.get(agent.name)
            if result is None:
                continue
            async with agent._metrics_lock:
                agent._metrics.runs += 1
                if result.status == "success":
                    agent._metrics.successes += 1
                else:
                    agent._metrics.failures += 1
                agent._metrics.last_run_at = time.time()

    def summary(self) -> str:
        """Return a human-readable multi-line summary of every agent's run counts and cost."""
        lines = [f"Swarm: {len(self._agents)} agents"]
        lines.append("-" * 80)
        for agent in self._agents:
            m = agent.metrics()
            lines.append(
                f"{agent.name}: {agent.provider.value}/{agent.model or 'default'} "
                f"({agent.role}) - Runs: {m.runs}, Cost: ${m.cost_usd:.4f}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"AgentSet({len(self._agents)} agents)"


class SwarmRuntimeError(Exception):
    """Raised when a swarm execution fails, is cancelled, or ends without a completion event."""
    pass


__all__ = [
    "Provider",
    "Secret",
    "Agent",
    "AgentSet",
    "AgentEngramView",
    "AgentMemoryView",
    "AgentMetrics",
    "AgentResult",
    "ExecutionReport",
    "SwarmReport",
    "SwarmRuntimeError",
    "AgentBuildError",
]
