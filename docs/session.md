# Session API

The session is your infrastructure hub. It boots the engine, manages subsystem lifecycles, and exposes every tool to your code. 

Agents do the thinking. The session provides the tools. You create one session per workflow.

## Quickstart

Open a session, verify the engine health, and run an agent.

```python
import asyncio
from pathlib import Path
from irvin import irvin_session, Agent, Provider, Secret

async def main():
    # workspace accepts both str and pathlib.Path
    async with irvin_session(workspace=Path("./my-project")) as session:
        health = session.health()
        print(health["status"])

        coder = Agent(
            session=session,
            provider=Provider.OpenAI,
            api_key=Secret.env("OPENAI_API_KEY"),
            model="gpt-4o-mini",
            name="coder",
        )
        
        result = await coder.run("Fix the failing tests in auth.py")
        print(result.status)

asyncio.run(main())
```

The context manager boots the engine, yields the session, and guarantees a clean shutdown when the block exits. This happens even if your code crashes.

## The Context Manager

`irvin_session` is an async context manager. It handles the entire engine lifecycle.

```python
from pathlib import Path

async with irvin_session(
    workspace=Path("/path/to/project"),
    models_path=Path("/shared/models"),
    budget_usd=5.00,
) as session:
    pass
```

### Parameters

| Parameter | Type | Purpose | Default |
| :--- | :--- | :--- | :--- |
| `workspace` | `str` or `Path` | Force a specific project root. | Auto-discover via `.irvin.json` |
| `models_path` | `str` or `Path` | Override ONNX models folder. | `<workspace>/.irvin/models` |
| `subsystems` | `dict` | Tune LSP, memory, or search configs. | `None` |
| `budget_usd` | `float` | Hard cap on total session spend. | `None` (unlimited) |

> 🟢 **Tip:** Always use `irvin_session` instead of calling `create_engine()` directly. It prevents resource leaks and orphaned LSP servers. Passing a `pathlib.Path` is fully supported and often cleaner than string manipulation.

## The Infrastructure Toolbelt

The `IrvinSession` object exposes every subsystem API as a cached property. You pay zero overhead for tools you never use, and subsequent accesses return the exact same instance.


### Code Intelligence and Editing

```python
location = await session.lsp.find_definition("authenticate_user", "src/auth.py")
result = await session.lsp.apply_diff(diff_text)
```

### Version Control

```python
status = await session.git.status()
oid = await session.git.commit("Refactor authentication module")
await session.git.push(remote="origin")
```

### Search and Navigation

```python
results = await session.search.hybrid_search(
    query="JWT token validation",
    top_k=5,
    alpha=0.6,
)

nodes = await session.graph.query(seeds=["UserModel"], depth=2)
```

### Memory and Engrams

```python
await session.memory.index(
    content="Always use async/await for database calls",
    priority="high",
    tags=["python", "database"],
)

await session.engram.store(
    content="User hated the verbose logging format",
    valence=-0.8,
    importance=0.9,
)
```

### Security and Execution

```python
output = await session.sandbox.execute(
    command="pytest",
    args=["tests/test_auth.py", "-q"],
    timeout_ms=60000,
)

has_access = session.security.has_permission("ci-bot", "git_write")
```

## Context Compression

Reduce token counts before sending long conversations to an LLM. The ONNX pipeline preserves semantic meaning while stripping redundancy.

```python
messages = [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": "Explain the auth module... [2000 words]"},
]

result = await session.compress(messages, session_id="chat-123")

print(f"Saved {result['tokens_saved']} tokens")
print(f"Integrity score: {result['integrity_score']}")
compressed_messages = result['messages']
```

Pass a `session_id` to maintain stateful compression across multiple calls in the same conversation. When omitted, the engine creates a new context automatically.

## Health and Metrics

Monitor the engine and track costs across your entire session. 

```python
health = session.health()
if not health["is_operational"]:
    print("Warning: Some subsystems are degraded.")
    for name, available in health.get("subsystems", {}).items():
        print(f"  {name}: {'✅' if available else '❌'}")

metrics = session.metrics
print(f"Total LLM calls: {metrics['llm_calls']}")
print(f"Session cost: ${metrics['cost_usd']:.4f}")
```

The `metrics` property returns a live dictionary containing `runs`, `llm_calls`, `input_tokens`, `output_tokens`, `cost_usd`, and `budget_usd`.

## Dynamic Configuration

You can tweak subsystem configs on the fly. 

```python
async with irvin_session() as session:
    new_config = {
        "memory": {"max_entries": 50000},
        "search": {"bm25_weight": 0.4}
    }
    
    session.set_subsystems_config(new_config)
    
    current = session.get_subsystems_config()
    print(current["search"]["bm25_weight"])  # 0.4
```

> 🟡 **Warning:** Subsystem configuration is validated strictly. Unknown keys or wrong types raise `IrvinConfigError` immediately. Always validate your dictionary structure before passing it.

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinNotInitializedError` | Using a tool after the session closed. | Keep your code inside the `async with irvin_session()` block. |
| `IrvinConfigError` | Passing invalid JSON or unknown keys to `set_subsystems_config`. | Validate your dictionary structure against the subsystems schema. |
| `ValueError: session_budget_usd must be positive` | Budget cap is zero or negative. | Pass a float greater than `0.0`, or omit the argument. |

## Full Reference

```python
@asynccontextmanager
async def irvin_session(
    workspace: str | Path | None = None,
    models_path: str | Path | None = None,
    subsystems: dict | None = None,
    budget_usd: float | None = None,
) -> AsyncIterator[IrvinSession]: ...

class IrvinSession:
    @property
    def lsp(self) -> LspAPI: ...
    
    @property
    def guardian(self) -> GuardianAPI: ...
    
    @property
    def skills(self) -> SkillsAPI: ...
    
    @property
    def graph(self) -> GraphAPI: ...
    
    @property
    def sandbox(self) -> SandboxAPI: ...
    
    @property
    def mcp(self) -> McpAPI: ...
    
    @property
    def telemetry(self) -> TelemetryAPI: ...
    
    @property
    def search(self) -> SearchAPI: ...
    
    @property
    def risk(self) -> RiskAPI: ...
    
    @property
    def git(self) -> GitAPI: ...
    
    @property
    def engram(self) -> EngramAPI: ...
    
    @property
    def changelog(self) -> ChangelogAPI: ...
    
    @property
    def historian(self) -> HistorianAPI: ...
    
    @property
    def github(self) -> GitHubAPI: ...
    
    @property
    def stats(self) -> StatsAPI: ...
    
    @property
    def security(self) -> SecurityAPI: ...
    
    @property
    def license(self) -> LicenseAPI: ...
    
    @property
    def memory(self) -> MemoryAPI: ...
    
    @property
    def swarm(self) -> SwarmAPI: ...
    
    @property
    def metrics(self) -> dict: ...
    
    def health(self) -> dict: ...
    
    def set_subsystems_config(self, config: dict) -> dict: ...
    
    def get_subsystems_config(self) -> dict: ...
    
    async def compress(
        self, 
        messages: list[dict], 
        session_id: str | None = None
    ) -> dict: ...
```

## Production Checklist

Before shipping session code to production, verify these items:

* [ ] You wrapped all engine interactions in `async with irvin_session()`.
* [ ] You set a `budget_usd` to prevent runaway API costs.
* [ ] You pinned the `workspace` path explicitly in CI/CD environments (using `Path` or `str`).
* [ ] You check `session.health()["is_operational"]` before running critical autonomous loops.
* [ ] You handle `IrvinBaseError` exceptions to catch retryable network or storage issues.
* [ ] You remember that subsystem access (`session.lsp`, `session.git`, etc.) is synchronous and requires no `await`.
* [ ] You use `session.metrics` as a property, not a method call.

## What to read next

* [Agents](agent.md): Bind an LLM provider to the session and run autonomous workflows.
* [Engine](engine.md): Deep dive into workspace discovery and configuration precedence.
* [Loops](loops.md): Run iterative autonomous execution with convergence detection.
* [Exceptions](exceptions.md): Understand the full error hierarchy that flows through every session operation.
