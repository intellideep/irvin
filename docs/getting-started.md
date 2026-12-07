# Getting Started

Welcome to Irvin. This page gives you the mental model you need before diving into the API reference.

Irvin is an **LLM orchestration engine** that turns natural-language goals into verified code changes. It combines a runtime core, infrastructure tools, and autonomous workflows into a single Python SDK.

## What Irvin Does

Most AI coding assistants stop at "generate a patch." Irvin goes further:

1. **Plans** the work by querying your code graph and memory
2. **Executes** changes through the Language Server Protocol
3. **Validates** every edit against compiler errors and security rules
4. **Heals** failures automatically by rewriting broken patches
5. **Commits** verified changes to Git and opens pull requests

You describe what you want. Irvin figures out how to do it safely.

## Architecture Overview

The SDK has four layers. Each layer builds on the one below it.

```mermaid
graph TB
    subgraph "Layer 4: Orchestration"
        Loop[Loop<br/>Iterative execution]
        Swarm[Swarm<br/>Multi-agent parallel]
    end

    subgraph "Layer 3: Workflows"
        Agent[Agent<br/>LLM + identity + memory]
    end

    subgraph "Layer 2: Infrastructure"
        Session[IrvinSession<br/>Tool hub]
    end

    subgraph "Layer 1: Runtime"
        Engine[Engine<br/>Core runtime]
    end

    subgraph "Infrastructure Tools"
        LSP[LSP]
        Git[Git]
        Search[Search]
        Guardian[Guardian]
        Sandbox[Sandbox]
        Memory[Memory]
    end

    Engine --> Session
    Session --> LSP
    Session --> Git
    Session --> Search
    Session --> Guardian
    Session --> Sandbox
    Session --> Memory

    Agent --> Session
    Loop --> Agent
    Swarm --> Agent
```

### Layer 1: Engine

The **Engine** is the runtime core. It boots every subsystem, resolves workspace paths, and manages the configuration precedence chain. You rarely interact with it directly.

### Layer 2: Session

The **Session** is your infrastructure hub. It exposes every tool (LSP, Git, Search, Guardian, Sandbox, Memory) through a single async context manager. The session guarantees a clean shutdown when your code exits.

### Layer 3: Agent

An **Agent** is an LLM bound to a session. It carries credentials, a memory namespace, and workflows like `run`, `heal`, and `edit`. The agent does the thinking; the session provides the tools.

### Layer 4: Orchestration

**Loops** wrap a single agent and execute it iteratively until a verification command passes. **Swarms** spawn multiple agents in parallel to tackle massive refactors that exceed a single agent's context window.

## The 5-Minute Mental Model

Here is the simplest way to think about Irvin:

```python
import asyncio
from pathlib import Path
from irvin import irvin_session, Agent, Provider, Secret

async def main():
    # 1. Open a session (boots the engine, yields tools)
    # Accepts str or pathlib.Path for the workspace
    async with irvin_session(workspace=Path("./my-project")) as session:
        
        # 2. Create an agent (binds an LLM to the session)
        coder = Agent(
            session=session,
            provider=Provider.OpenAI,
            api_key=Secret.env("OPENAI_API_KEY"),
            model="gpt-4o-mini",
            name="coder",
        )
        
        # 3. Run a goal (agent plans, edits, validates, commits)
        result = await coder.run("Fix the failing tests in auth.py")
        print(result.status)  # "success" or "failed"

asyncio.run(main())
```

That is the entire happy path. Everything else in the SDK builds on this foundation.

## Glossary: 10 Terms You Need to Know

| Term | Definition | Where to Learn More |
| :--- | :--- | :--- |
| **Engine** | The runtime core that boots every subsystem and owns their lifecycle. You create one engine per session. | [Engine API](engine.md) |
| **Session** | The infrastructure hub that exposes tools like LSP, Git, and Search. Managed by the `irvin_session` context manager. | [Session API](session.md) |
| **Agent** | An LLM bound to a session. Carries credentials, memory namespace, and workflows like `run`, `heal`, `edit`. | [Agent API](agent.md) |
| **Loop** | Iterative autonomous execution. Wraps an agent and runs it until a verification command passes or the iteration cap is hit. | [Loops API](loops.md) |
| **Swarm** | Multi-agent orchestration. Spawns independent agents in isolated Git worktrees to solve massive refactors in parallel. | [Swarm API](swarm.md) |
| **Guardian** | Safety enforcement. Intercepts code changes and validates them against regex patterns, AST queries, and LSP diagnostics. | [Guardian API](guardian.md) |
| **Engram** | Biological memory. Stores memories with emotional valence and importance, applying Ebbinghaus decay curves over time. | [Engrams API](engram.md) |
| **Healer** | Self-correction subsystem. Diagnoses errors, generates patches, validates them in the sandbox, and retries automatically. | [Agent Healing](agent.md#heal-an-error-auto-fix-loop) |
| **Code Graph** | Dependency mapping. Represents your repository as a directed network of files, classes, and functions. | [Code Graph API](graph.md) |
| **Compression** | Token reduction. The ONNX pipeline preserves semantic meaning while stripping redundancy from LLM prompts. | [Session Compression](session.md) |

## Common Patterns

### Pattern 1: Single Agent, Single Goal

Use this for straightforward tasks that fit in one agent's context window.

```python
async with irvin_session() as session:
    agent = Agent(
        session=session,
        provider=Provider.OpenAI,
        api_key=Secret.env("OPENAI_API_KEY"),
        model="gpt-4o-mini",
        name="docstring-writer",
    )
    
    result = await agent.run("Add docstrings to every public function")
    print(f"Cost: ${result.cost_usd:.4f} | Tokens: {result.tokens_in + result.tokens_out}")
```

### Pattern 2: Self-Correcting Loop

Use this when you need the agent to retry until tests pass.

```python
async with irvin_session() as session:
    agent = Agent(
        session=session,
        provider=Provider.OpenAI,
        api_key=Secret.env("OPENAI_API_KEY"),
        model="gpt-6.2-astra",
        name="test-fixer",
    )
    
    loop = agent.as_loop(
        max_iterations=10,
        threshold=90,
        verify_command="pytest tests/ -q",
    )
    
    report = await loop.run("Fix all failing tests")
    print(f"Converged: {report.success} | Best Score: {report.best_score}/100")
```

### Pattern 3: Parallel Swarm

Use this for cross-module refactors that exceed a single agent's context.

```python
async with irvin_session() as session:
    backend = Agent(
        session=session, 
        provider=Provider.OpenAI, 
        api_key=Secret.env("OPENAI_KEY"), 
        model="gpt-6.2", 
        role="backend", 
        name="backend-dev"
    )
    frontend = Agent(
        session=session, 
        provider=Provider.Anthropic, 
        api_key=Secret.env("ANTHROPIC_KEY"), 
        model="claude-5-opus", 
        role="frontend", 
        name="frontend-dev"
    )
    
    team = backend + frontend
    report = await team.run("Add user profile page with avatar upload")
    print(report.summary)
```

## What to Read Next

Now that you understand the architecture, choose your path:

- **I want to run my first agent** → [Agent API](agent.md)
- **I need to understand the tools** → [Session API](session.md)
- **I want autonomous self-correction** → [Loops API](loops.md)
- **I need to enforce safety rules** → [Guardian API](guardian.md)
- **I want to track costs and usage** → [Stats API](stats.md)

## Quick Reference Card

Print this or keep it open while you code:

```python
from irvin import irvin_session, Agent, Provider, Secret

async with irvin_session() as session:

    # Create agent
    agent = Agent(
        session=session, 
        provider=Provider.OpenAI, 
        api_key=Secret.env("OPENAI_KEY"), 
        model="gpt-4o",
        name="my-agent",
    )

    # Run goal
    result = await agent.run("Fix auth module")

    # Heal error
    await agent.heal("TypeError at line 42", verify_command="pytest")

    # Targeted edit
    await agent.edit("src/auth.py", old_text="def login():", new_text="def login(user: str):")

    # Check health
    health = session.health()
    print(health["status"])

    # Git operations
    await session.git.commit("Fix auth")
    await session.git.push()

    # Search code
    results = await session.search.hybrid_search("JWT validation", top_k=5)

    # Validate diff
    validation = await session.guardian.validate_diff(diff_text)

    # Run in sandbox
    sandbox_result = await session.sandbox.execute("pytest", args=["tests/"])
```

> 🟢 **Tip:** Notice that `session.health()` is **synchronous**. It reads in-memory engine state without crossing the async boundary, so you never need to `await` it. The same applies to `session.metrics` and `session.get_subsystems_config()`.

## Need Help?

- **Something not working?** → Check the [Exceptions](exceptions.md) hierarchy to understand retryable vs fatal errors.
- **Full API reference** → Browse the sidebar navigation.
- **Report a bug** → [GitHub Issues](https://github.com/intellideep/irvin/issues)

---

**Next:** [Your First Agent →](agent.md)
```
