# Loops

A Loop wraps a single Agent and executes it iteratively against a goal. It runs until the evaluation score reaches your convergence threshold or the maximum iteration count is exhausted.

Every failed iteration is automatically routed through the agent's own healer subsystem. The agent diagnoses its own mistakes and self-corrects without your intervention.

## Quickstart

Create an agent, wrap it in a loop, and run it against a goal.

```python
import asyncio
from irvin import irvin_session, Agent, Provider, Secret

async def main():
    async with irvin_session() as session:
        coder = Agent(
            session=session,
            provider=Provider.OpenAI,
            api_key=Secret.env("OPENAI_API_KEY"),
            model="gpt-6,2-astra",
            name="coder",
        )

        # Wrap the agent in a loop
        fixer_loop = coder.as_loop(
            max_iterations=10,
            threshold=90,
            verify_command="pytest tests/ -q",
        )

        report = await fixer_loop.run("Fix all failing tests in the auth module")
        
        print(f"Converged: {report.converged}")
        print(f"Best score: {report.best_score}")
        print(f"Iterations: {report.total_iterations}")

asyncio.run(main())
```

The loop streams events in the background. It stops automatically when the verification command passes with a score above your threshold.

## Iteration Controls

You tune the loop's stopping conditions when you create it.

| Parameter | Type | Purpose | Default |
| :--- | :--- | :--- | :--- |
| `max_iterations` | `int` | Hard cap on loop cycles. Must be `>= 1`. | `100` |
| `threshold` | `int` | Target score (0-100) to stop iterating. | `85` |
| `timeout_secs` | `int` | Wall-clock limit for the entire loop. Must be `>= 1`. | `3600` |
| `auto_commit` | `bool` | Git commit the changes on success. | `False` |
| `enable_learning` | `bool` | Synthesize skills from successful fixes. | `True` |
| `verify_command` | `str` or `None` | Shell command to grade each iteration. Auto-detected when `None`. | `None` |

> 🟢 **Tip:** Always provide a `verify_command` like `cargo test` or `npm run test`. Without it, the loop relies on the LLM's self-evaluation, which is much less reliable than a real test suite.

### Loop properties

Once created, you can inspect the loop configuration through read-only properties:

```python
loop = coder.as_loop(max_iterations=15, threshold=90)

print(loop.agent.name)          # The wrapped agent's name
print(loop.max_iterations)      # 15
print(loop.threshold)           # 90
print(loop.timeout_secs)        # 3600
print(loop.auto_commit)         # False
print(loop.enable_learning)     # True
print(loop.verify_command)      # None (auto-detect)
```

## The LoopReport

When the loop finishes, it returns a `LoopReport` dataclass. This object contains the full history of what the agent tried, including every iteration's score, integrity, and modified files.

```python
report = await fixer_loop.run("Migrate database to PostgreSQL")

if report.converged:
    print(f"Success in {report.successful_iterations} iterations!")
    print(f"Loop ID: {report.loop_id}")
    print(f"Summary: {report.summary}")
else:
    print(f"Failed. Best score was {report.best_score}/100.")
    for iteration in report.iterations:
        if not iteration.is_successful:
            print(f"  Iteration {iteration.iteration} failed: {iteration.error}")
```

### LoopReport fields

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `goal` | `str` | The objective passed to `run()`. |
| `success` | `bool` | `True` when the loop reached its convergence threshold. |
| `kind` | `str` | Always `"loop"` for single-loop execution. |
| `agent_name` | `str` | Name of the agent that executed the loop. |
| `loop_id` | `str` | Unique identifier for this loop execution. |
| `iterations` | `list[IterationSummary]` | Full history of every cycle attempted. |
| `best_score` | `int` | Highest evaluation score achieved (0-100). |
| `avg_integrity` | `float` | Average semantic integrity across all iterations. |
| `total_iterations` | `int` | Number of cycles executed before stopping. |
| `files_changed` | `list[str]` | All files modified across every iteration. |
| `summary` | `str` | Human-readable summary of the execution. |
| `duration_secs` | `float` | Total wall-clock time of the entire loop. |
| `agents` | `dict[str, AgentResult]` | Per-agent results inherited from `ExecutionReport`. |

### LoopReport computed properties

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `successful_iterations` | `int` | Cycles that completed without errors. |
| `failed_iterations` | `int` | Cycles that produced errors and triggered the healer. |
| `converged` | `bool` | `True` when `success` is `True` **and** `best_score > 0`. |

> 🟡 **Note:** `LoopReport` inherits from `ExecutionReport`, so it also carries the base fields `goal`, `success`, `kind`, `agents`, and `duration_secs`. The loop-specific fields (`loop_id`, `iterations`, `best_score`, etc.) are added on top.

### IterationSummary fields

Every cycle inside `report.iterations` exposes these metrics:

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `iteration` | `int` | The cycle number (1, 2, 3...). |
| `score` | `int` | Evaluation score from 0 to 100. |
| `integrity` | `float` | Semantic integrity (0.0 to 1.0). |
| `duration_secs` | `float` | Time taken for this specific cycle. |
| `files_changed` | `list[str]` | Files modified during this cycle. |
| `error` | `str` or `None` | Error message if the cycle failed. |

### IterationSummary computed properties

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `is_successful` | `bool` | `True` when `error` is `None`. |
| `total_files_changed` | `int` | Count of files modified in this cycle. |

## Running a Loop

The `run()` method is the only way to execute a loop. It streams events from the Rust orchestrator until a `completed`, `failed`, or `cancelled` event arrives.

```python
try:
    report = await loop.run("Add rate limiting to the API")
    print(report.summary)
except LoopRuntimeError as e:
    print(f"Loop failed: {e}")
```

`run()` raises `IrvinValidationError` if the goal is empty, and `LoopRuntimeError` if the loop fails, is cancelled, or times out.

## Tournaments (LoopSet)

You can compose multiple loops using the `+` operator. This creates a `LoopSet` that runs your loops as a tournament. Each underlying agent competes independently to solve the goal.

```python
async with irvin_session() as session:
    # Agent 1: OpenAI
    gpt_loop = Agent(
        session=session, provider=Provider.OpenAI,
        api_key=Secret.env("OPENAI_KEY"), model="gpt-6.2",
        name="gpt-agent",
    ).as_loop(threshold=95)

    # Agent 2: Anthropic
    claude_loop = Agent(
        session=session, provider=Provider.Anthropic,
        api_key=Secret.env("ANTHROPIC_KEY"), model="claude-5-opus",
        name="claude-agent",
    ).as_loop(threshold=95)

    # Compose them into a tournament
    tournament = gpt_loop + claude_loop

    # Run the tournament - returns a SwarmReport
    swarm_report = await tournament.run("Refactor the payment gateway")
    print(f"Winner: {swarm_report.winner}")
    print(f"Success: {swarm_report.success}")
```

### LoopSet properties

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `loops` | `tuple[Loop, ...]` | Immutable tuple of all loops in the set. |
| `agents` | `list[Agent]` | Underlying agents extracted from each loop. |
| `len(tournament)` | `int` | Number of loops in the set. |

### Adding a Judge

Attach a judge agent to evaluate the competitors blindly. The judge should ideally use a different LLM provider family to prevent bias.

```python
judge = Agent(
    session=session,
    provider=Provider.Gemini,
    api_key=Secret.env("GEMINI_KEY"),
    model="gemini-3.8-pro",
    name="judge",
)

tournament = (gpt_loop + claude_loop).judged_by(judge)
swarm_report = await tournament.run("Refactor the payment gateway")
print(f"Winner: {swarm_report.winner}")
```

### Custom strategies

Override the default tournament strategy or pass extra configuration to the swarm orchestrator.

```python
# Use parallel execution instead of tournament
tournament = (gpt_loop + claude_loop).with_strategy("parallel")

# Tournament with custom max rounds
tournament = (gpt_loop + claude_loop).with_strategy(
    "tournament", 
    max_rounds=5
)
```

When no judge is attached and no strategy is set, `LoopSet.run()` defaults to `"tournament"` with `max_rounds=3`.

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: agent cannot be None` | Passed `None` to the Loop constructor. | Ensure your Agent is fully initialized before calling `as_loop()`. |
| `IrvinValidationError: threshold must be between 0 and 100` | Passed a score outside the valid range. | Clamp your threshold integer between `0` and `100`. |
| `IrvinValidationError: max_iterations must be at least 1` | Passed zero or a negative iteration limit. | Use `1` or higher for `max_iterations`. |
| `IrvinValidationError: timeout_secs must be positive` | Passed zero or a negative timeout. | Use `1` or higher for `timeout_secs`. |
| `IrvinValidationError: goal cannot be empty` | Passed an empty or whitespace-only goal to `run()`. | Provide a meaningful task description. |
| `IrvinValidationError: LoopSet requires at least one loop` | Created a LoopSet with an empty list. | Compose at least one Loop using `+`. |
| `LoopRuntimeError` | The loop failed, was cancelled, or timed out. | Inspect `report.iterations` to see which cycle crashed and why. |

## Full Reference

```python
class LoopRuntimeError(Exception):
    """Raised when a loop execution fails or is cancelled."""
    pass

class Loop:
    def __init__(
        self,
        agent: Agent,
        max_iterations: int = 100,
        threshold: int = 85,
        timeout_secs: int = 3600,
        auto_commit: bool = False,
        enable_learning: bool = True,
        verify_command: str | None = None,
    ): ...

    # Read-only properties
    @property
    def agent(self) -> Agent: ...
    @property
    def max_iterations(self) -> int: ...
    @property
    def threshold(self) -> int: ...
    @property
    def timeout_secs(self) -> int: ...
    @property
    def auto_commit(self) -> bool: ...
    @property
    def enable_learning(self) -> bool: ...
    @property
    def verify_command(self) -> str | None: ...

    async def run(self, goal: str) -> LoopReport: ...

    def __add__(self, other: Loop | LoopSet) -> LoopSet: ...

class LoopSet:
    def __init__(self, loops: list[Loop]) -> None: ...

    @property
    def loops(self) -> tuple[Loop, ...]: ...
    @property
    def agents(self) -> list[Agent]: ...
    def __len__(self) -> int: ...

    def judged_by(self, judge: Agent) -> LoopSet: ...
    def with_strategy(self, strategy: str, **kwargs) -> LoopSet: ...
    async def run(self, goal: str) -> SwarmReport: ...

    def __add__(self, other: Loop | LoopSet) -> LoopSet: ...

@dataclass
class IterationSummary:
    iteration: int
    score: int
    integrity: float
    duration_secs: float
    files_changed: list[str]
    error: str | None

    @property
    def is_successful(self) -> bool: ...
    @property
    def total_files_changed(self) -> int: ...

@dataclass
class LoopReport(ExecutionReport):
    agent_name: str
    loop_id: str
    iterations: list[IterationSummary]
    best_score: int
    avg_integrity: float
    total_iterations: int
    files_changed: list[str]
    summary: str
    kind: str  # Always "loop"

    @property
    def successful_iterations(self) -> int: ...
    @property
    def failed_iterations(self) -> int: ...
    @property
    def converged(self) -> bool: ...
```

## Production Checklist

Before deploying autonomous loops to production, verify:

* [ ] You set a strict `timeout_secs` to prevent infinite compute billing.
* [ ] You provide a deterministic `verify_command` (like a test suite) rather than relying on LLM self-evaluation.
* [ ] You wrap the loop execution in a `try/except` block catching `LoopRuntimeError`.
* [ ] You use `auto_commit=True` only in isolated Git branches, never on `main`.
* [ ] You configure `max_iterations` to a reasonable number (10-20) to prevent context window exhaustion.
* [ ] You inspect `report.loop_id` for correlating loop executions in telemetry and changelog entries.
* [ ] You check `report.converged` rather than just `report.success` to confirm the loop actually improved beyond zero.

## What to read next

* [Agents](agent.md): Understand the healer subsystem that powers the self-correction inside each loop iteration.
* [Swarm API](swarm.md): Dive deeper into advanced tournament strategies and merge resolution for LoopSets.
* [Git API](git.md): Learn how to programmatically undo hard resets if an `auto_commit` loop breaks your branch.
* [Exceptions](exceptions.md): Handle `LoopRuntimeError` alongside the base exception hierarchy.
