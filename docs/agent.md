# Agents

An Agent is an LLM bound to a session. It carries its provider, credentials, model, memory namespace, and hidden state. Everything an agent does (plan, edit, heal, remember) flows through this single object.

Infrastructure tools (LSP, search, git, sandbox) live on the session. Workflows (`run`, `heal`, `edit`, `consolidate`, `as_loop`) live on the agent. This separation keeps identity and infrastructure cleanly apart.

## Quickstart

You need an active session before creating an agent. The session is your infrastructure hub that exposes tools like LSP and Git.

```python
import asyncio
from irvin import irvin_session, Agent, Provider, Secret

async def main():
    # 1. Open a session (boots the engine, yields tools)
    async with irvin_session("./my-project") as session:
        
        # 2. Create an agent (binds an LLM to the session)
        coder = Agent(
            session=session,
            provider=Provider.OpenAI,
            api_key=Secret.env("OPENAI_API_KEY"),
            model="gpt-6.2-astra",
            name="coder",
        )
        
        # 3. Single LLM call (chat completion)
        result = await coder.run("Explain async/await in Python")
        print(result.text)
        
        # 4. Autonomous execution (plan -> execute -> validate -> commit)
        loop = coder.as_loop(max_iterations=10, threshold=85)
        report = await loop.run("Add docstrings to every public function")
        print(f"Success: {report.success}, Score: {report.best_score}/100")

asyncio.run(main())
```

The agent exposes two complementary execution modes: **`run()`** for direct LLM interactions, and **`as_loop()`** for autonomous multi-step workflows that plan, edit, validate and commit.

## Providers and Secrets

Every agent needs a provider and credentials. The `Provider` enum covers all supported LLM backends. The `Secret` class keeps keys out of logs and source control.

### Supported providers

| Provider | Value | Notes |
| :--- | :--- | :--- |
| OpenAI | `openai` | GPT family |
| Anthropic | `anthropic` | Claude family |
| DeepSeek | `deepseek` | DeepSeek family |
| OpenRouter | `openrouter` | Multi-provider router |
| Qwen | `qwen` | Alibaba Qwen family |
| Ollama | `ollama` | Local models, no API key needed |
| Gemini | `gemini` | Google Gemini family |
| Custom | `custom` | Any OpenAI-compatible endpoint |

### Secret sources

Never pass a raw string directly as `api_key`. Wrap it with a `Secret` method so the engine masks it in telemetry.

```python
# From an environment variable (recommended for CI)
Secret.env("OPENAI_API_KEY")

# From a literal string (only in scripts, never committed)
Secret.literal("sk-...")

# From the OS keychain (most secure for desktop)
Secret.keyring("openai-api-key")

# From a file (Docker secrets, mounted volumes)
Secret.path("~/.secrets/openai.key")
```

### Custom endpoints

`Provider.Custom` requires a `base_url` pointing at an OpenAI-compatible endpoint. You can override the HTTP method, headers, and request body template.

```python
local_agent = Agent(
    session=session,
    provider=Provider.Custom,
    api_key=Secret.literal("not-needed"),
    model="llama3.1:70b",
    base_url="http://localhost:11434/v1",
    body_template='{"model": "{{model}}", "messages": {{messages}}, "stream": {{stream}}}',
    name="local-llama",
)
```

> 🟡 **Warning:** Placeholders like `{{messages}}`, `{{stream}}`, `{{temperature}}`, and `{{max_tokens}}` must remain unquoted in your `body_template`. Quoting them turns them into strings instead of JSON arrays or booleans, which raises an `AgentBuildError`.

## Execution Modes

Agents expose two complementary execution modes. Choose based on whether your task needs a single LLM response or a full autonomous workflow.

### Chat Completion with `run()`

Execute a single LLM call and receive the generated text along with token and cost metrics. This mode is ideal for Q&A, text generation, reasoning, and any task that needs one direct response from the model.

```python
result = await agent.run(
    goal="Explain the difference between async and threading in Python",
    timeout_secs=60.0,
)

print(result.status)         # "success" or "failed"
print(result.text)           # The generated text
print(result.cost_usd)       # Cost of this LLM call
print(result.tokens_in)      # Prompt tokens consumed
print(result.tokens_out)     # Completion tokens generated
print(result.llm_calls)      # Number of LLM API requests made
print(result.duration_secs)  # Wall-clock time
```

### Autonomous Execution with `as_loop()`

Execute a full plan-and-execute workflow where the agent plans, edits files, runs verification commands, and heals errors across multiple iterations until the goal is achieved or the evaluation threshold is reached. This mode powers the autonomous self-improvement loop that integrates with the Planner, Healer, Guardian, and Git subsystems.

```python
loop = agent.as_loop(
    max_iterations=15,
    threshold=85,
    timeout_secs=1800,
    auto_commit=False,
    enable_learning=True,
    verify_command="pytest -q",
)

report = await loop.run("Refactor the authentication module to use JWT")

print(report.success)              # True if threshold was met
print(report.best_score)           # Highest evaluation score (0-100)
print(report.total_iterations)     # How many iterations it took
print(report.avg_integrity)        # Average semantic integrity
print(report.files_changed)        # List of modified file paths
```

Each iteration of the loop goes through four phases:

```mermaid
graph LR
    A[Generate Plan] --> B[Execute Tasks]
    B --> C[Evaluate Results]
    C --> D{Score >= threshold?}
    D -->|Yes| E[Success]
    D -->|No| F{Iterations left?}
    F -->|Yes| G[Heal & Retry]
    F -->|No| H[Failed]
    G --> A
```

### AgentResult properties

The `AgentResult` returned by `run()` carries the LLM response text, cost metrics, cache utilization, and a cumulative metrics snapshot.

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `agent_name` | `str` | Identifier of the agent that produced this result. |
| `status` | `str` | `"success"` or `"failed"`. |
| `text` | `str` | The text generated by the LLM. |
| `cost_usd` | `float` | Total LLM cost for this call. |
| `tokens_in` | `int` | Prompt tokens consumed. |
| `tokens_out` | `int` | Completion tokens generated. |
| `cache_read_tokens` | `int` | Prompt tokens served from provider cache. |
| `cache_write_tokens` | `int` | Prompt tokens written to provider cache. |
| `llm_calls` | `int` | Number of language model requests made. |
| `model` | `str` or `None` | The model identifier used for this run. |
| `duration_secs` | `float` | Wall-clock time of the call. |
| `error` | `str` or `None` | Error message when `status` is `"failed"`. |
| `metrics` | `AgentMetrics` | Cumulative metrics folded into the agent. |

### LoopReport properties

The `LoopReport` returned by `as_loop().run()` carries the full autonomous execution history, convergence data, and the list of files modified by the agent.

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `goal` | `str` | The original goal passed to the loop. |
| `success` | `bool` | `True` if the evaluation threshold was reached. |
| `loop_id` | `str` | Unique identifier for this loop execution. |
| `agent_name` | `str` | Name of the underlying agent running the loop. |
| `total_iterations` | `int` | Number of iterations executed. |
| `iterations` | `list[IterationSummary]` | Detailed history of every iteration with scores and files changed. |
| `best_score` | `int` | Highest evaluation score across iterations (0-100). |
| `avg_integrity` | `float` | Average semantic integrity of generated changes. |
| `files_changed` | `list[str]` | Paths of every file the agent touched. |
| `duration_secs` | `float` | Wall-clock time of the entire loop. |
| `summary` | `str` | Human-readable summary of the execution. |

## Choosing the Right Mode

| Scenario | Recommended mode |
| :--- | :--- |
| Ask a question about the codebase | `run()` |
| Generate text, summaries, or explanations | `run()` |
| Create, edit, or refactor files | `as_loop().run()` |
| Run tests and fix failures automatically | `as_loop().run()` |
| Multi-step implementation tasks | `as_loop().run()` |
| One-shot code review | `run()` |
| Continuous improvement until verification passes | `as_loop().run()` |

## Core Workflows

### Heal an error (auto-fix loop)

Pass a stacktrace or error message. The healer diagnoses the root cause, generates a patch, validates it in the sandbox, and retries until the error is gone.

```mermaid
graph LR
    A[Error message] --> B[Diagnose root cause]
    B --> C[Generate patch]
    C --> D[Sandbox validate]
    D --> E{Verify passes?}
    E -->|Yes| F[Apply patch]
    E -->|No| G{Attempts left?}
    G -->|Yes| B
    G -->|No| H[Return failure]
    F --> I[Return success]
```

```python
fix = await agent.heal(
    error_message="TypeError: 'NoneType' object is not iterable at auth.py:42",
    verify_command="pytest tests/test_auth.py -q",
    max_attempts=3,
    timeout_secs=300.0,
    session_id=None,  # Optional: pass a UUID to resume from a previous aborted attempt
)

print(fix["resolved"])         # True if the error is gone
print(fix["attempts_made"])    # how many patches were tried
print(fix["final_diff"])       # the patch that worked (or None)
```

### Targeted editing

Use this when you know exactly what to change. The agent locates `old_text` in the file and substitutes `new_text`.

```python
result = await agent.edit(
    file_path="src/auth.py",
    old_text="def login(user, password):",
    new_text="def login(user: str, password: str) -> Token:",
)
print(result["success"])  # True if the edit applied
```

### Engram consolidation

Run a biological memory consolidation cycle scoped to this agent. Episodic memories cluster into semantic summaries, and forgotten ones decay.

```python
report = await agent.consolidate()
print(f"Processed {report['episodic_processed']} episodic memories")
print(f"Created {report['semantic_created']} semantic summaries")
```

## Agent Composition (Swarms)

Agents compose with the `+` operator into an `AgentSet`. Sets run as swarms in parallel by default, or as a tournament when a judge is attached.

```mermaid
graph TB
    subgraph "Parallel Swarm (no judge)"
        A1[Agent 1] --> W1[Worktree 1]
        A2[Agent 2] --> W2[Worktree 2]
        A3[Agent 3] --> W3[Worktree 3]
        W1 --> M[Auto-merge]
        W2 --> M
        W3 --> M
    end
    
    subgraph "Tournament (with judge)"
        B1[Agent 1] --> J[Judge evaluates blindly]
        B2[Agent 2] --> J
        B3[Agent 3] --> J
        J --> R[Refinement directives]
        R --> B1
        R --> B2
    end
```

### Parallel swarm

```python
async with irvin_session() as session:
    backend = Agent(session=session, provider=Provider.OpenAI, api_key=Secret.env("OPENAI_KEY"), model="gpt-6.2", role="backend", name="backend")
    frontend = Agent(session=session, provider=Provider.Anthropic, api_key=Secret.env("ANTHROPIC_KEY"), model="claude-5", role="frontend", name="frontend")
    tests = Agent(session=session, provider=Provider.OpenAI, api_key=Secret.env("OPENAI_KEY"), model="gpt-6.2", role="tests", name="tests")

    team = backend + frontend + tests
    report = await team.run("Add user profile page with avatar upload")
    print(report.summary)
```

### Tournament with a judge

Attach a judge agent that evaluates candidates blindly. The judge should run on a different provider family to avoid bias.

```python
judge = Agent(
    session=session,
    provider=Provider.Gemini,
    api_key=Secret.env("GEMINI_KEY"),
    model="gemini-3.8-flash",
    name="judge",
)

team = (backend + frontend + tests).judged_by(judge)
report = await team.run("Add user profile page with avatar upload")
print(f"Winner: {report.winner}")
```

### Streaming events

For long-running swarms, stream events instead of waiting for the final report.

```python
async for event in team.stream("Add user profile page"):
    print(event["type"], event.get("agent_name", ""))
    if event["type"] == "completed":
        break
```

### Human-readable summary

For logging and dashboards, `summary()` returns a multi-line string with each agent's provider, model, role, run count, and cost:

```python
print(team.summary())
# Swarm: 3 agents
# 
# backend: openai/gpt-6.5 (backend) - Runs: 1, Cost: $0.0234
# frontend: anthropic/claude-5 (frontend) - Runs: 1, Cost: $0.0087
# tests: openai/gpt-6.5 (tests) - Runs: 1, Cost: $0.0012
```

## Agent-Scoped Memory

Every agent gets its own slice of the memory indexer and engram store. Memories written by one agent are invisible to another unless you explicitly enable sharing.

Await the `memory()` or `engram()` properties once and reuse the returned view objects.

```python
async with irvin_session() as session:
    fixer = Agent(session=session, provider=Provider.OpenAI, api_key=Secret.env("KEY"), model="gpt-6.5", name="fixer")

    # Long-term semantic memory
    memory = await fixer.memory()
    await memory.index(
        content="Always prefer dataclasses over typed dicts",
        priority="high",
        tags=["style", "python"],
    )

    hits = await memory.search("data structure preference", top_k=5)
    
    # Biological memory with emotional valence
    engrams = await fixer.engram()
    await engrams.store(
        content="User rejected unwrap() in production code",
        valence=-0.6,
        importance=0.9,
    )
    
    recalled = await engrams.recall("unwrap safety", top_k=3)
```

### Agent Metrics

Every agent tracks cumulative execution metrics. The `ssm_iterations` counter is only incremented when `ssm_recurrent=True` on the agent spec.

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `runs` | `int` | Total `run()` and `heal()` invocations. |
| `llm_calls` | `int` | Language model requests made. |
| `successes` | `int` | Runs that reached their goal. |
| `failures` | `int` | Runs that ended in error. |
| `prompt_tokens` | `int` | Cumulative input tokens. |
| `completion_tokens` | `int` | Cumulative output tokens. |
| `cost_usd` | `float` | Cumulative spend. |
| `latency_p50_ms` | `float` | Median latency of LLM calls in milliseconds. |
| `latency_p95_ms` | `float` | 95th percentile latency of LLM calls in milliseconds. |
| `ssm_iterations` | `int` | SSM hidden-state updates (recurrent agents only). |
| `last_run_at` | `float` or `None` | Unix timestamp of the most recent run. |

Reset metrics between benchmark runs with `await agent.reset_metrics()`.

## Runtime Control

### Cancel a running operation

Stop the current `run()` or `heal()` call mid-flight. The agent's cancellation token is signaled, and the underlying Rust task aborts gracefully. Returns `True` if a task was actively cancelled, `False` if the agent was idle.

```python
import asyncio

async with irvin_session() as session:
    coder = Agent(session=session, provider=Provider.OpenAI, api_key=Secret.env("KEY"), model="gpt-4o")

    # Start a long-running task
    task = asyncio.create_task(coder.run("Refactor the entire auth module"))

    # Cancel it after 30 seconds
    await asyncio.sleep(30)
    was_cancelled = await coder.cancel()
    print(f"Cancelled: {was_cancelled}")
```

> 🟢 **Tip:** `cancel()` is cooperative. The agent checks the cancellation token between LLM calls and file edits. It does not forcefully kill the process.

### Reset metrics between runs

When benchmarking agents or running multiple goals in sequence, reset the accumulated metrics to get a clean slate. This clears `runs`, `llm_calls`, `cost_usd`, `prompt_tokens`, and all other counters.

```python
# First benchmark run
result_a = await coder.run("Fix auth module")
print(f"Run A cost: ${coder.metrics().cost_usd:.4f}")

# Reset for clean measurement
await coder.reset_metrics()

# Second benchmark run
result_b = await coder.run("Fix payment module")
print(f"Run B cost: ${coder.metrics().cost_usd:.4f}")  # Only reflects Run B
```

## Cloning Agents

Use `clone_with`, `with_role`, or `with_seeds` to derive variants without mutating the original.

```python
reviewer = coder.clone_with(
    role="reviewer",
    model="gpt-4o",
    temperature=0.2,
    name="reviewer",
)

rust_expert = coder.with_role("rust-expert").with_seeds(["tokio", "serde"])
```

## Full Reference: Agent Constructor

The constructor accepts 30+ parameters. They are grouped into five categories below.

### Required Parameters

These must be provided for every agent.

| Parameter | Type | Purpose |
| :--- | :--- | :--- |
| `session` | `IrvinSession` | The active infrastructure session from `irvin_session()`. |
| `provider` | `Provider` \| `str` | LLM backend (e.g., `Provider.OpenAI`, `"anthropic"`). |

### Identity & Identity Sharing

| Parameter | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `api_key` | `Secret` \| `str` \| `None` | `None` | Credentials. Auto-wrapped as `Secret.literal` if passed as a raw string. |
| `model` | `str` \| `None` | `None` | Model identifier (e.g., `"gpt-4o"`, `"claude-3-5-sonnet"`). |
| `role` | `str` | `"generic"` | Role label injected into the system prompt for context. |
| `name` | `str` \| `None` | Auto-generated ¹ | Unique identifier. Defaults to `{provider}_{counter}`. |
| `seeds` | `list[str]` \| `None` | `None` | Code graph seed symbols for context extraction. |

> ¹ **Auto-generated names:** When `name` is omitted, the SDK builds it as `{provider}_{N}` using a **process-wide** counter. The counter increments for every `Agent` created in the current Python process, regardless of session or scope. It does **not** reset between `irvin_session` blocks. Always pass an explicit `name` when agent identity matters for memory scoping, telemetry dashboards, or swarm reports.

### LLM Sampling Parameters

Control how the LLM generates output. All are optional and provider-specific.

| Parameter | Type | Default | Valid Range |
| :--- | :--- | :--- | :--- |
| `temperature` | `float` \| `None` | `None` | `0.0` to `2.0` |
| `top_p` | `float` \| `None` | `None` | `0.0` to `1.0` |
| `max_tokens` | `int` \| `None` | `None` | Positive integer |
| `stop` | `list[str]` \| `None` | `None` | Any list of stop sequences |
| `frequency_penalty` | `float` \| `None` | `None` | `-2.0` to `2.0` |
| `presence_penalty` | `float` \| `None` | `None` | `-2.0` to `2.0` |
| `seed` | `int` \| `None` | `None` | Integer for deterministic output |
| `thinking_budget_tokens` | `int` \| `None` | `None` | Reasoning token budget (Anthropic only) |
| `enable_prompt_caching` | `bool` | `False` | Toggle provider prompt caching |
| `stream` | `bool` | `False` | Enable streaming responses |

### Sharing & Memory Parameters

Control how this agent shares state with others in a swarm.

| Parameter | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `share_memory` | `bool` | `True` | Other agents can read my long-term memories. |
| `share_engrams` | `bool` | `True` | Other agents can read my biological engrams. |
| `share_skills` | `bool` | `True` | Synthesized skill macros are shared with the swarm. |
| `ssm_recurrent` | `bool` | `False` | Enable State Space Model recurrent hidden state. |
| `consolidate_on_finish` | `bool` | `False` | Run engram consolidation automatically after completion. |
| `budget_usd` | `float` \| `None` | `None` | Hard spend cap in USD for this specific agent. |

### Custom Provider Parameters

Only used when `provider=Provider.Custom`. Ignored for all other providers.

| Parameter | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `base_url` | `str` \| `None` | `None` | **Required** for Custom. Full URL to OpenAI-compatible endpoint. |
| `headers` | `dict` \| `None` | `None` | Custom HTTP headers for every request. |
| `method` | `str` \| `None` | `None` | HTTP method override (`GET`, `POST`, `PUT`, `DELETE`, `PATCH`). |
| `body_template` | `str` \| `None` | `None` | Custom JSON request body template with placeholders. |
| `content_type` | `str` \| `None` | `None` | Custom HTTP Content-Type header. |
| `timeout_secs` | `int` \| `None` | `None` | Per-call timeout in seconds. Must be positive. |

### Healer Parameters

Control the auto-fix loop used by `agent.heal()`.

| Parameter | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `verify_command` | `str` \| `None` | `None` | Shell command the healer uses to validate patches (e.g., `"pytest -q"`). |
| `healer_max_attempts` | `int` \| `None` | `None` | Maximum retry loops for the healer subsystem. |
| `healer_timeout_secs` | `int` \| `None` | `None` | Timeout for each individual healer attempt. |

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `AgentBuildError: temperature must be between 0.0 and 2.0` | Out-of-range sampling parameter. | Clamp `temperature` to `[0.0, 2.0]`. |
| `AgentBuildError: Provider.Custom requires base_url` | Custom provider without an endpoint. | Pass `base_url="https://your-endpoint/v1"`. |
| `AgentBuildError: body_template must not quote {{messages}}` | Placeholder wrapped in quotes. | Use `{{messages}}` unquoted so it renders as a JSON array. |
| `TypeError: Agent requires an active IrvinSession` | Passed `None` as the session. | Open `irvin_session()` first and pass the yielded object. |
| `ValueError: Agent 'x' belongs to a different session` | Mixed agents in one `AgentSet`. | All agents in a swarm must share the exact same session instance. |
| `AgentBuildError: timeout_secs must be > 0` | Non-positive timeout. | Use a positive integer, or omit the argument. |
| `LoopRuntimeError: Execution failed` | Loop terminated without reaching the threshold. | Review `verify_command`, iteration count, and workspace initialization. |

## Production Checklist

Before shipping agent code to production, verify these items:

* [ ] API keys are loaded via `Secret.env()` or `Secret.keyring()`, never hardcoded.
* [ ] Every agent has a `budget_usd` set to prevent runaway costs in autonomous loops.
* [ ] Timeouts are configured for `run()` and `heal()` calls.
* [ ] Autonomous tasks use `as_loop().run()` instead of `run()` to get full plan-and-execute behavior.
* [ ] Agents in swarms share the same session instance.
* [ ] You call `reset_metrics()` between benchmark runs to keep telemetry clean.
* [ ] The judge agent uses a different provider family than the competitors to prevent bias.
* [ ] Verification commands (`verify_command`) are set for healer and loop workflows.
* [ ] You wrapped the entire flow in `irvin_session` so the engine always shuts down.

## What to read next

* [Loops](loops.md): Wrap an agent in an iterative autonomous execution loop with convergence detection.
* [Session API](session.md): Understand the infrastructure context manager that owns the engine.
* [Swarm Orchestration](swarm.md): Dive deeper into advanced tournament strategies and merge resolution for AgentSets.
* [Memory API](memory.md): Learn how long-term semantic memory works under the hood.
