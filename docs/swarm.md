# Swarm

A Swarm spawns multiple independent agents to solve a complex goal in parallel. Each agent extracts its own subgraph from the codebase, executes a plan in an isolated Git worktree, and produces a candidate solution.

You use swarms to tackle massive refactors, full-stack feature implementations, or cross-module migrations that a single agent cannot hold in its context window.

> 🟡 **Warning:** The swarm orchestrator requires an active **Pro** or **Enterprise** license. On a Free tier, `orchestrate` raises `IrvinSwarmError`. Check availability first with `session.swarm.is_available()` (synchronous).

## Quickstart

Open a session, declare your team, and orchestrate a parallel execution.

```python
import asyncio
from irvin import irvin_session
from irvin.swarm import AgentSpec

async def main():
    async with irvin_session() as session:
        if not session.swarm.is_available():
            print("Swarm orchestrator not available. Check Pro license.")
            return

        agents = [
            AgentSpec(id="backend", role="backend", provider="openai", model="gpt-4o", seeds=["auth", "db"]),
            AgentSpec(id="frontend", role="frontend", provider="anthropic", model="claude-3-5-sonnet", seeds=["ui", "react"]),
            AgentSpec(id="tests", role="tests", provider="openai", model="gpt-4o-mini", seeds=["pytest"]),
        ]

        result = await session.swarm.orchestrate(
            goal="Add user profile page with avatar upload",
            agents=agents,
        )
        
        swarm_id = result["swarm_id"]
        print(f"Swarm started: {swarm_id}")

        # Consume the event stream
        async for event in await session.swarm.events(swarm_id):
            print(event["type"], event.get("agent_id", ""))
            if event["type"] in ("completed", "failed"):
                break

asyncio.run(main())
```

The orchestrator creates isolated Git worktrees for each agent. They work in parallel and their results are merged automatically.

## Explicit Orchestration

Define exactly which agents run, what models they use, and which code symbols they focus on. This is the **recommended approach** for production workloads where reproducibility matters.

```python
from irvin.swarm import AgentSpec, JudgeSpec

agents = [
    AgentSpec(id="rust-expert", role="backend", provider="anthropic", seeds=["tokio", "serde"]),
    AgentSpec(id="python-expert", role="backend", provider="openai", seeds=["fastapi", "pydantic"]),
]

# Add a judge to evaluate the candidates blindly
judge = JudgeSpec(
    provider="gemini",
    max_rounds=3,
    use_llm_judge=True,
    top_k_for_refinement=2,
)

result = await session.swarm.orchestrate(
    goal="Migrate the HTTP client from reqwest to hyper",
    agents=agents,
    judge=judge,
)
```

When you attach a `JudgeSpec`, the swarm switches from parallel mode to tournament mode. The judge runs blind cross-family evaluation and issues iterative refinement directives to the top candidates.

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `goal` | `str` | Yes | Natural-language objective for the swarm. Must be non-empty. |
| `agents` | `list[AgentSpec \| dict]` | Yes | At least one agent specification. |
| `judge` | `JudgeSpec \| dict \| None` | No | Tournament judge for blind evaluation. |

## AgentSpec — Full Configuration

Each `AgentSpec` declares a single swarm participant with its identity, role, LLM provider, and optional overrides for sampling, custom endpoints, sharing, and healer behavior.

### Basic fields

| Field | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `str` | Yes | Unique agent identifier. |
| `role` | `str` | Yes | Role label injected into the system prompt. |
| `provider` | `str` | Yes | LLM provider name (e.g., `"openai"`, `"anthropic"`). |
| `model` | `str` or `None` | No | Model identifier. Falls back to provider default. |
| `seeds` | `list[str]` | No | Code graph seed symbols for subgraph extraction. |

### Provider configuration overrides

Override registry defaults for this specific agent.

| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `api_key` | `str`, `Secret`, or `dict` | `None` | Credential override (literal, env var, or dict form). |
| `base_url` | `str` or `None` | `None` | Custom endpoint URL for OpenAI-compatible providers. |
| `temperature` | `float` or `None` | `None` | Sampling temperature (0.0 to 2.0). |
| `top_p` | `float` or `None` | `None` | Nucleus sampling parameter (0.0 to 1.0). |
| `max_tokens` | `int` or `None` | `None` | Maximum completion tokens. |
| `stop` | `list[str]` | `[]` | Stop sequences. |
| `frequency_penalty` | `float` or `None` | `None` | Frequency penalty (-2.0 to 2.0). |
| `presence_penalty` | `float` or `None` | `None` | Presence penalty (-2.0 to 2.0). |
| `seed` | `int` or `None` | `None` | Deterministic output seed. |
| `thinking_budget_tokens` | `int` or `None` | `None` | Reasoning token budget (Anthropic only). |
| `enable_prompt_caching` | `bool` | `False` | Toggle provider prompt caching. |

### Custom endpoint configuration

Only relevant when `provider="custom"`. Ignored for all other providers.

| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `headers` | `dict[str, str]` or `None` | `None` | Custom HTTP headers. |
| `method` | `str` or `None` | `None` | HTTP method override (`GET`, `POST`, etc.). |
| `body_template` | `str` or `None` | `None` | Custom JSON request body template with placeholders. |
| `content_type` | `str` or `None` | `None` | Custom HTTP Content-Type header. |
| `timeout_secs` | `int` or `None` | `None` | Per-call timeout. |
| `stream` | `bool` | `False` | Enable streaming responses. |

### Sharing configuration

Control how this agent shares state with others in the swarm.

| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `share_skills` | `bool` | `True` | Share synthesized skill macros. |
| `share_memory` | `bool` | `True` | Share long-term memories with swarm peers. |
| `share_engrams` | `bool` | `True` | Share biological engrams. |
| `consolidate_on_finish` | `bool` | `False` | Run engram consolidation after completion. |

### SSM and Healer

| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `ssm_recurrent` | `bool` | `False` | Enable State Space Model recurrent hidden state. |
| `verify_command` | `str` or `None` | `None` | Shell command the healer uses to validate patches. |
| `healer_max_attempts` | `int` or `None` | `None` | Maximum retry loops for the healer subsystem. |
| `healer_timeout_secs` | `int` or `None` | `None` | Timeout for each individual healer attempt. |

## JudgeSpec — Tournament Evaluation

When attached to `orchestrate`, the judge evaluates competing agents blindly and issues refinement directives.

```python
from irvin.swarm import JudgeSpec

judge = JudgeSpec(
    provider="gemini",           # Different family from competitors
    max_rounds=3,                # Tournament rounds
    use_llm_judge=True,          # LLM-powered verdicts
    top_k_for_refinement=2,      # Top candidates receive directives
)
```

| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `provider` | `str` or `None` | `None` | Judge's LLM provider. Use a different family from competitors to prevent bias. |
| `max_rounds` | `int` | `3` | Maximum tournament rounds before forced resolution. |
| `use_llm_judge` | `bool` | `True` | Enable LLM-powered structured verdicts. |
| `top_k_for_refinement` | `int` | `2` | Number of top candidates that receive iterative refinement directives. |

## Legacy Auto-Assignment

If you do not want to manually declare agents, use the legacy orchestrator. It extracts keywords from your goal, queries the code graph, and automatically assigns agents to specialized roles.

```python
result = await session.swarm.orchestrate_legacy(
    goal="Refactor the payment gateway to support Stripe webhooks",
    max_agents=4,
)
```

> 🟡 **Warning:** Legacy auto-assignment is non-deterministic. The number of agents and their seeds depend on keyword extraction heuristics. Use explicit `orchestrate` for CI/CD pipelines and reproducible runs.

## Streaming Live Events

Swarms can run for minutes or hours. Subscribe to the event stream to build live dashboards, send Slack notifications, or stream progress to a CLI.

```python
stream = await session.swarm.events(swarm_id)

async for event in stream:
    event_type = event.get("type")
    
    if event_type == "agent_progress":
        print(f"[{event['agent_id']}] {event['message']}")
    elif event_type == "conflict_detected":
        print(f"Merge conflict in {event['file']}")
    elif event_type == "completed":
        print("Swarm finished successfully.")
        break
    elif event_type == "failed":
        print(f"Swarm failed: {event.get('error')}")
        break
```

The stream yields parsed dictionaries. It terminates automatically when the swarm reaches a terminal state (completed, failed, or cancelled).

### Event types

| Type | When it fires |
| :--- | :--- |
| `started` | Swarm orchestrator initialized. |
| `agent_started` | Individual agent begins plan execution. |
| `agent_progress` | Agent reports intermediate progress. |
| `agent_completed` | Agent finished its worktree. |
| `agent_failed` | Agent crashed or exhausted healer retries. |
| `conflict_detected` | Merge conflict between agent worktrees. |
| `completed` | All agents finished and merge succeeded. |
| `failed` | Swarm terminated with an unrecoverable error. |

### The merge summary

When a swarm completes, the final event contains a `merge_summary` block describing how candidate solutions were combined:

```python
async for event in stream:
    if event.get("type") == "completed":
        merge = event.get("merge_summary", {})
        print(f"Clean: {merge.get('clean')}")
        print(f"Merged: {merge.get('merged_count')} agents")
        print(f"Conflicts: {merge.get('conflicts_count')} files")
```

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `clean` | `bool` | `True` when the merge produced zero conflicts. |
| `merged_count` | `int` | Number of agent worktrees successfully merged. |
| `conflicts_count` | `int` | Number of files with merge conflicts. |

## Orchestrate and Stream (Convenience Method)

For quick prototyping or scripts that don't need explicit agent declarations, use `orchestrate_and_stream`. It combines legacy auto-assignment with event streaming into a single async generator, saving you from manually wiring `orchestrate_legacy` + `events`.

```python
async with irvin_session() as session:
    async for event in session.swarm.orchestrate_and_stream(
        goal="Refactor the payment gateway to support Stripe webhooks",
        max_agents=4,
    ):
        event_type = event.get("type")
        if event_type == "agent_progress":
            print(f"[{event['agent_id']}] {event['message']}")
        elif event_type == "completed":
            print(f"Swarm finished: {event.get('summary')}")
            break
        elif event_type == "failed":
            print(f"Swarm failed: {event.get('error')}")
            break
```

Each yielded dictionary is already parsed from JSON, so you can inspect event fields directly without calling `json.loads` or `safe_json_parse`.

### When to use this method

- ✅ Prototyping in notebooks or REPL sessions.
- ✅ One-off CLI scripts where agent composition does not matter.
- ✅ Live dashboards that need minimal boilerplate.

### When NOT to use this method

- ❌ CI/CD pipelines — legacy auto-assignment is non-deterministic. Use `orchestrate` with explicit `AgentSpec` declarations instead.
- ❌ Production workloads where reproducibility is required.
- ❌ Scenarios where you need to attach a `JudgeSpec` for tournament mode (this method does not accept a judge parameter).

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `goal` | `str` | Yes | — | Natural-language objective for the swarm. Must be non-empty. |
| `max_agents` | `int` or `None` | No | CPU cores (capped at 16) | Cap on parallel agents. Must be at least `1` when provided. |

## Managing Swarm State

Swarm state persists in SQLite. If your Python script crashes, you can query the status or cancel the swarm from a different process.

```python
# Check status
status = await session.swarm.status(swarm_id)
print(f"Current state: {status['status']}")

# Cancel a runaway swarm
await session.swarm.cancel(swarm_id)
```

### Finding orphaned swarms

Use `pending_swarm_ids()` to find orphaned swarms that were created but never consumed. This method is **synchronous** — it reads the in-memory set directly without crossing the async boundary.

```python
orphans = session.swarm.pending_swarm_ids()
for sid in orphans:
    print(f"Orphaned swarm: {sid}")
    await session.swarm.cancel(sid)
```

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: goal cannot be empty` | Passed an empty string to `orchestrate`. | Provide a clear, natural-language objective. |
| `IrvinValidationError: at least one agent specification is required` | Passed an empty list to `agents`. | Define at least one `AgentSpec` in your team. |
| `IrvinValidationError: max_agents must be at least 1` | Passed `0` or a negative integer to legacy methods. | Use `1` or higher, or omit the argument. |
| `IrvinValidationError: swarm_id cannot be empty` | Passed an empty string to `status`, `cancel`, or `events`. | Provide a valid swarm ID. |
| `IrvinSwarmError: Swarm feature blocked by license` | Running on a Free tier license. | Activate a Pro or Enterprise license to unlock multi-agent orchestration. |
| `IrvinSwarmError: No active event stream` | Called `events()` on a swarm that already finished. | Check `status()` first, or ensure you subscribe immediately after `orchestrate`. |

## Full Reference

```python
class SwarmAPI:
    async def orchestrate(
        self,
        goal: str,
        agents: list[AgentSpec | dict[str, Any]],
        judge: JudgeSpec | dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    
    async def orchestrate_legacy(
        self,
        goal: str,
        max_agents: int | None = None,
    ) -> dict[str, Any]: ...
    
    async def orchestrate_and_stream(
        self,
        goal: str,
        max_agents: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]: ...
    
    async def status(self, swarm_id: str) -> dict[str, Any]: ...
    
    async def cancel(self, swarm_id: str) -> dict[str, Any]: ...
    
    async def events(self, swarm_id: str) -> AsyncJsonStream: ...
    
    def pending_swarm_ids(self) -> list[str]: ...
    
    def is_available(self) -> bool: ...

@dataclass
class AgentSpec:
    id: str
    role: str
    provider: str
    model: str | None = None
    seeds: list[str] = field(default_factory=list)
    
    # Provider overrides
    api_key: str | Secret | None = None
    base_url: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stop: list[str] = field(default_factory=list)
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    thinking_budget_tokens: int | None = None
    enable_prompt_caching: bool = False
    
    # Custom endpoint
    headers: dict[str, str] | None = None
    method: str | None = None
    body_template: str | None = None
    content_type: str | None = None
    timeout_secs: int | None = None
    stream: bool = False
    
    # Sharing
    share_skills: bool = True
    share_memory: bool = True
    share_engrams: bool = True
    consolidate_on_finish: bool = False
    
    # SSM & Healer
    ssm_recurrent: bool = False
    verify_command: str | None = None
    healer_max_attempts: int | None = None
    healer_timeout_secs: int | None = None

@dataclass
class JudgeSpec:
    provider: str | None = None
    max_rounds: int = 3
    use_llm_judge: bool = True
    top_k_for_refinement: int = 2
```

## Production Checklist

Before deploying autonomous swarms to production, verify these items:

* [ ] You use explicit `orchestrate` with `AgentSpec` declarations instead of legacy auto-assignment for deterministic CI/CD runs.
* [ ] You attach a `JudgeSpec` running on a different LLM provider family to prevent cross-contamination bias during tournaments.
* [ ] You consume the `events` stream to monitor long-running swarms and trigger alerts on `conflict_detected` or `failed` events.
* [ ] You verify `is_available()` before orchestrating, as swarms require an active Pro license and a fully initialized code graph.
* [ ] You handle `IrvinSwarmError` gracefully to clean up Git worktrees if the orchestrator crashes mid-execution.
* [ ] You use `pending_swarm_ids()` (synchronous) at startup to detect and cancel orphaned swarms from crashed processes.
* [ ] You reserve `orchestrate_and_stream` for prototyping only — never for CI/CD or production workflows.
* [ ] You set `healer_max_attempts` and `verify_command` on each `AgentSpec` when the swarm's goal involves code editing.
* [ ] You check `merge_summary["conflicts_count"]` in the completion event before auto-merging the final branch.

## What to read next

* [Agents](agent.md): Understand the individual agent lifecycle, healer subsystem, and memory scoping that powers each swarm participant.
* [Loops](loops.md): Learn how to wrap a single agent in an iterative loop before composing it into a larger swarm.
* [Risk API](risk.md): Evaluate the blast radius of the final merged swarm output before pushing it to your main branch.
* [Exceptions](exceptions.md): Handle `IrvinSwarmError` alongside the base exception hierarchy for robust error recovery.
