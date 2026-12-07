# Documentation Index

This is the complete map of the I.R.V.I.N. Every page answers one specific question. Find the category that matches your current goal, then jump to the exact module you need.

## 🚀 Core Runtime

*   [**Engine**](engine.md)
    The runtime core. Boots every subsystem, resolves workspace paths, and manages the configuration precedence chain.
    *Use this when:* You need to understand how the engine starts, how `.irvin.json` is loaded, or how to force a specific workspace root.

*   [**Session API**](session.md)
    The infrastructure hub. An async context manager that yields the toolbelt and guarantees a clean shutdown.
    *Use this when:* You are writing the main entry point of your script and need access to LSP, Git, Search, or Sandbox tools.

## 🤖 AI Workflows & Orchestration

*   [**Agents**](agent.md)
    An LLM bound to a session. Carries credentials, memory namespaces, and workflows like `run`, `heal`, and `edit`.
    *Use this when:* You want an AI to execute a goal, fix a stacktrace, or apply a targeted text replacement.

*   [**Loops**](loops.md)
    Iterative autonomous execution. Wraps an agent and runs it until a verification command passes or the iteration cap is hit.
    *Use this when:* You need an agent to self-correct against a test suite without human intervention.

*   [**Swarm**](swarm.md)
    Multi-agent orchestration. Spawns independent agents in isolated Git worktrees to solve massive refactors in parallel.
    *Use this when:* A single agent cannot hold the entire codebase context, or you want to run a blind tournament with a judge.

## 🧠 Memory & Context

*   [**Memory**](memory.md)
    Long-term semantic indexing. Stores user preferences, past corrections, and architectural decisions as vector embeddings.
    *Use this when:* You want your agents to remember rules across different sessions and prioritize critical constraints.

*   [**Engrams**](engram.md)
    Biological memory. Stores memories with emotional valence and importance, applying Ebbinghaus decay curves over time.
    *Use this when:* You want memories to fade naturally unless reinforced by user feedback or emotional weight.

*   [**Skills**](skills.md)
    Continuous learning. Extracts reusable macros from successful agent interactions and surfaces them during future tasks.
    *Use this when:* You want the engine to automatically learn and apply coding patterns that worked in the past.

*   [**Historian**](historian.md)
    Git timeline analysis. Indexes commit history with semantic embeddings to answer natural-language questions about code evolution.
    *Use this when:* You need to know why a specific module changed six months ago or track a symbol's history.

## 🛠️ Code Intelligence

*   [**LSP (Language Server Protocol)**](lsp.md)
    Code navigation and safe editing. Finds definitions, tracks references, reads compiler errors, and applies diffs safely.
    *Use this when:* You need exact symbol resolution or want to guarantee a code edit does not introduce compiler errors.

*   [**Code Graph**](graph.md)
    Dependency mapping. Represents your repository as a directed network of files, classes, and functions.
    *Use this when:* You need to trace the blast radius of a change or find all callers of a specific function.

*   [**Search**](search.md)
    Hybrid retrieval. Combines BM25 lexical matching, semantic vector similarity, and code graph expansion.
    *Use this when:* You need to inject relevant code snippets into an LLM prompt or build a developer-facing search feature.

*   [**Guardian**](guardian.md)
    Safety enforcement. Intercepts code changes and validates them against regex patterns, AST queries, and LSP diagnostics.
    *Use this when:* You want to block unsafe AI edits, prevent hardcoded secrets, or enforce team coding standards.

*   [**Risk**](risk.md)
    Blast radius evaluation. Scores code mutations from 0 to 100 based on dependencies, branch protection, and technical debt.
    *Use this when:* You need to enforce human approval gates before an autonomous agent merges code.

## ⚙️ Execution & Integrations

*   [**Sandbox**](sandbox.md)
    Kernel-level isolation. Executes commands using Linux namespaces, seccomp BPF, and Landlock filesystem restrictions.
    *Use this when:* You need to run untrusted code, build scripts, or test suites safely without risking the host machine.

*   [**Git**](git.md)
    Version control. Wraps repository state, diffs, commits, history logs, and remote push/fetch operations.
    *Use this when:* Your agents need to commit their work, undo a bad iteration, or push a branch to a remote.

*   [**GitHub**](github.md)
    Pull request management. Handles GitHub App authentication, creates PRs, and posts review comments.
    *Use this when:* You want your autonomous loops to automatically open draft PRs and summarize their changes.

*   [**MCP (Model Context Protocol)**](mcp.md)
    The programmatic bridge. Exposes Irvin tools as JSON-RPC endpoints for external AI clients.
    *Use this when:* You are building a custom Python wrapper to connect Irvin to Claude Desktop, Cursor, or Cline.

*   [**MCP Server**](mcp_server.md)
    The standalone process. Boots the engine and blocks on standard input/output to serve external AI assistants.
    *Use this when:* You are configuring your `claude_desktop_config.json` to run Irvin as a background daemon.

## 📊 Observability & Governance

*   [**Telemetry**](telemetry.md)
    Prometheus metrics. Exposes compression efficiency, LLM latency, cache hit rates, and circuit breaker states.
    *Use this when:* You are wiring the SDK into Datadog, Grafana, or Prometheus to monitor production health.

*   [**Stats**](stats.md)
    Usage tracking. Persists LLM invocations, token counts, and cost metrics in SQLite.
    *Use this when:* You need to build a billing dashboard, audit API costs, or track compression savings.

*   [**Changelog**](changelog.md)
    Automated documentation. Tracks every AI-driven code change, assesses risk, and generates impact narratives.
    *Use this when:* You need to audit what an agent changed, or generate Markdown summaries for pull requests.

*   [**Security**](security.md)
    Role-based access control. Enforces permissions with an admin-by-default model for single-user environments.
    *Use this when:* You need to restrict a CI bot to read-only access or lock down swarm execution in a shared workspace.

*   [**License**](license.md)
    Feature gates. Manages offline JWT verification, hardware fingerprinting, and Pro/Enterprise tier unlocking.
    *Use this when:* You need to check if advanced features like Swarm or Skills are unlocked on the current machine.

*   [**Exceptions**](exceptions.md)
    The error hierarchy. Maps Rust engine failures into Python exceptions with retryability flags and categories.
    *Use this when:* You are writing `try/except` blocks and need to know which errors are safe to retry.

## 🛡️ Reliability & Tooling
*   [**Circuit Breakers**](circuit_breaker.md)
    Failure protection. Monitors Redis, LLM, and LSP subsystems and opens circuits to prevent cascading failures.
    *Use this when:* You need to detect degraded subsystems and implement backoff strategies in agent loops.
*   [**CLI Reference**](cli.md)
    Command-line tool. Workspace initialization, diagnostics, Git operations, license management, and Guardian rules.
    *Use this when:* You are setting up a workspace, running health checks in CI/CD, or administering Guardian rules.
*   [**Troubleshooting**](troubleshooting.md)
    Common issues and fixes. Installation, engine startup, LSP, memory, license, and sandbox problems.
    *Use this when:* Something is not working and you need to diagnose the root cause quickly.

## 🧱 Foundation

*   [**Types**](types.md)
    Dataclasses and enums. Pure data shapes exchanged with the Rust engine. No side effects, no I/O.
    *Use this when:* You want IDE autocomplete and strict type safety when parsing raw JSON payloads from the FFI boundary.
