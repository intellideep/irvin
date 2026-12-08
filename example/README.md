# Examples Index

This is the complete map of the I.R.V.I.N. example scripts. Each script demonstrates one specific capability of the SDK. Find the category that matches your current goal, then run the exact script you need.

## 🚀 Getting Started

*   [**01_hello_agent.py**](01_hello_agent.py)
    The absolute basics. Boots an Irvin session, binds a Gemini-backed agent, and sends a single instruction to add docstrings. The engine plans the task, generates diffs, validates them, and writes the result to disk.
    *Use this when:* You want to see a single agent execute a goal, generate code, and report token usage and cost.

*   [**02_hybrid_search.ipynb**](02_hybrid_search.ipynb)
    Search strategies. Walks through BM25 (keyword), Vector (semantic), and Hybrid + Graph (combined signals) search on the same codebase.
    *Use this when:* You need to understand how the retrieval engine finds relevant code snippets and why hybrid search surfaces concepts without exact word matches.

## 🧠 Memory & Continuous Learning

*   [**10_engram_emotional_memory.ipynb**](10_engram_emotional_memory.ipynb)
    Biological memory. Stores memories with emotional valence and importance, applies Ebbinghaus decay, and reinforces or discards them with feedback.
    *Use this when:* You want to see how episodic engrams fade naturally over time unless reinforced by user interactions.

*   [**11_skill_synthesis.py**](11_skill_synthesis.py)
    Pattern distillation. Records similar successful interactions into a sliding window and distills them into a reusable macro pattern.
    *Use this when:* You want the engine to automatically learn and apply coding patterns that worked in the past without manual prompting.

*   [**12_memory_scoped_recall.ipynb**](12_memory_scoped_recall.ipynb)
    Contextual indexing. Stores user preferences with priority and tags, then searches with and without a `file_path` filter to narrow down the context.
    *Use this when:* You want your agents to remember specific rules for specific files (e.g., exact currency math in billing, explicit exceptions in auth).

*   [**23_learning_team.py**](23_learning_team.py)
    Shared consolidation. Creates three agents that record lessons, run an explicit consolidation cycle, and recall them in a fresh session.
    *Use this when:* You need to verify that episodic memories are correctly promoted to semantic knowledge and shared across a multi-agent team.

## 🤖 Autonomous Loops & Healing

*   [**04_self_healing_agent.py**](04_self_healing_agent.py)
    Automated debugging. Writes a module with a deliberate bug, captures the traceback, and hands it to the healer to fix and verify.
    *Use this when:* You want an agent to diagnose a stacktrace, propose a patch, and iterate until the verification command exits cleanly.

*   [**05_autonomous_loop.py**](05_autonomous_loop.py)
    Iterative refactoring. Wraps an agent in a loop that refactors a hardcoded dependency until a test suite passes or the iteration cap is hit.
    *Use this when:* You need an agent to self-correct against a test suite without human intervention, tracking score and integrity per cycle.

*   [**06_loop_with_custom_verifier.py**](06_loop_with_custom_verifier.py)
    External judges. Runs an autonomous loop where the verification command is a linter (Ruff) instead of a test suite.
    *Use this when:* You want the agent to iterate until static analysis tools report zero violations, ensuring code quality standards are met.

## 🐝 Swarm Orchestration

*   [**07_parallel_swarm.py**](07_parallel_swarm.py)
    Parallel execution. Spawns backend, frontend, and reviewer agents in isolated Git worktrees to solve a feature in parallel, then merges the results.
    *Use this when:* A single agent cannot hold the entire context, and you want independent candidates merged into a single branch.

*   [**08_tournament_with_judge.py**](08_tournament_with_judge.py)
    Blind competition. Two candidate agents implement the same goal in isolation, while a third agent (the judge) evaluates and refines the top entries.
    *Use this when:* You want to run a tournament to generate multiple diverse solutions and let an LLM pick the best implementation.

*   [**09_swarm_auto_assignment.py**](09_swarm_auto_assignment.py)
    Zero-config teams. Passes a goal to the `ContextAssigner`, which automatically decides how many agents to spawn and which subgraphs they receive.
    *Use this when:* You want the engine to dynamically build the optimal multi-agent team based on the complexity of the codebase.

*   [**24_budget_controlled_session.py**](24_budget_controlled_session.py)
    Spending caps. Starts a session with a micro-budget and launches a swarm, demonstrating how the engine fails fast when the financial cap is reached.
    *Use this when:* You need to enforce strict cost limits across all agent operations to prevent runaway API invoices.

## 🛠️ Code Intelligence & Safety

*   [**03_code_graph_explorer.ipynb**](03_code_graph_explorer.ipynb)
    Dependency mapping. Indexes the workspace with tree-sitter and walks the dependency graph outward from a seed symbol to measure the blast radius.
    *Use this when:* You need to trace callers, imports, and transitive dependencies before refactoring a core module.

*   [**13_guardian_rules_enforcer.ipynb**](13_guardian_rules_enforcer.ipynb)
    Pre-commit gates. Constructs synthetic diffs and evaluates them against Guardian regex policies in memory, blocking unsafe mutations.
    *Use this when:* You want to intercept AI-generated code and reject diffs that introduce forbidden patterns like `.unwrap()` in Rust.

*   [**14_risk_blast_radius.ipynb**](14_risk_blast_radius.ipynb)
    Impact scoring. Proposes a change to a public function and asks the risk engine to evaluate the modified lines based on the code graph.
    *Use this when:* You need to quantify the structural risk of a mutation and determine if human approval is required before merging.

*   [**22_security_audit.ipynb**](22_security_audit.ipynb)
    Vulnerability scanning. Feeds demo files containing hardcoded secrets, panics, and SQL injection risks to the Guardian validator.
    *Use this when:* You want to run a deterministic, read-only security audit to find known vulnerability classes before an agent touches the code.

## ⚙️ Execution & Integrations

*   [**15_sandboxed_execution.py**](15_sandboxed_execution.py)
    Kernel isolation. Demonstrates the three-tier sandbox model (namespaces, seccomp, Landlock) by executing scripts and enforcing timeouts and boundaries.
    *Use this when:* You need to run untrusted build scripts or test suites safely without risking the host machine or escaping the workspace.

*   [**16_github_pr_workflow.py**](16_github_pr_workflow.py)
    End-to-end CI. Reads a goal, fixes a bug, verifies it with tests, commits to a new branch, and opens a draft Pull Request via a GitHub App.
    *Use this when:* You want to wire the SDK into a full autonomous CI/CD pipeline that pushes code and opens PRs without human intervention.

*   [**17_mcp_server_stdio.py**](17_mcp_server_stdio.py)
    Protocol bridge. Prints the MCP handshake and tool catalog, then shows how to launch the stdio transport for external AI clients.
    *Use this when:* You are configuring Claude Desktop or Cursor to use Irvin's code graph, search, and execution tools via the Model Context Protocol.

*   [**21_full_stack_refactor.py**](21_full_stack_refactor.py)
    The complete lifecycle. Inspects the graph, runs a bounded loop to refactor a secret, validates with Guardian, commits, and optionally opens a PR.
    *Use this when:* You want to see every subsystem (Graph, Loop, Guardian, Git, GitHub) work together in a single, production-grade workflow.

## 📊 Observability & History

*   [**18_historian_narrative.ipynb**](18_historian_narrative.ipynb)
    Timeline analysis. Waits for the background indexer, then asks natural-language questions about code evolution and reads the generated narrative.
    *Use this when:* You need to query Git history semantically to understand why a specific module or symbol changed over time.

*   [**19_changelog_impact.py**](19_changelog_impact.py)
    Automated documentation. Runs a verified task, then reads the changelog entries produced by the write pipeline to generate an impact narrative.
    *Use this when:* You need to audit what an agent changed, track risk levels, and generate Markdown summaries for pull requests.

*   [**20_telemetry_prometheus.py**](20_telemetry_prometheus.py)
    Metrics exposition. Compresses a conversation, records latency and token savings, and exposes the Prometheus metrics registry.
    *Use this when:* You are wiring the SDK into Grafana or Datadog and need to verify that compression, LLM calls, and cache hits are being tracked.
