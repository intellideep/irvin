<h1 align="center">🧠 I.R.V.I.N</h1>

<p align="center">
  <b>Intelligent Reasoning & Vector Infrastructure Network</b><br>
  <i>LLMs propose diffs. I.R.V.I.N type-checks, sandboxes, heals, and logs every change before your repo sees it.</i><br>
  <b>Verification, sandboxing, and audit runtime for production code agents.</b>
</p>

<p align="center">
  <a href="https://pypi.org/project/irvin"><img src="https://img.shields.io/pypi/v/irvin?style=for-the-badge&color=0066cc&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT%20%2F%20Dual-blue?style=for-the-badge" alt="License"></a>
  <a href="docs/index.md"><img src="https://img.shields.io/badge/Docs-read%20now-8A2BE2?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Docs"></a>
  <a href="mailto:intellideeplabs@gmail.com"><img src="https://img.shields.io/badge/Email-support-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Email"></a>
</p>

<p align="center">
  <a href="#-the-problem"><b>The Problem</b></a> •
  <a href="#-quickstart"><b>Quickstart</b></a> •
  <a href="#pillars"><b>Pillars</b></a> •
  <a href="#-why-irvin"><b>Why I.R.V.I.N</b></a> •
  <a href="docs/index.md"><b>Docs</b></a> •
  <a href="#providers"><b>Providers</b></a> •
  <a href="#-open-core--licensing"><b>Licensing</b></a> •
  <a href="#roadmap"><b>Roadmap</b></a>
</p>

---

## 🚨 The Problem

AI agents work in demos and fail in production. They break main at 3 AM, touch restricted payment code, and start every session with zero memory of your architecture. You end up babysitting PRs instead of shipping.

Models aren't the bottleneck. Infrastructure is. I.R.V.I.N is a Rust-backed reliability layer with a native Python SDK that gives any LLM the memory, sandboxing, and guarantees of a senior engineer.

```mermaid
graph LR
    subgraph "Agent proposes"
        A[LLM Goal] --> B[Plan + Diff]
    end
    subgraph "I.R.V.I.N gates"
        B --> C{Guardian<br/>regex + AST}
        C -->|pass| D{LSP<br/>type check}
        D -->|pass| E{Risk<br/>blast radius}
        E -->|pass| F{Sandbox<br/>verify cmd}
    end
    subgraph "Safe commit"
        F -->|pass| G[Git commit]
        G --> H[Changelog<br/>narrative]
        H --> I[PR / merge]
    end
    F -->|fail| J[Healer<br/>self-correct]
    J --> B
```

Every edit passes four validation gates before touching disk. Every failure is diagnosed and retried inside an isolated sandbox. Every success is remembered, compressed, and audited.

---

## ⚡ Quickstart

Setup takes about a minute. You need Python 3.9+, one LLM API key, and roughly 600 MB of free disk for the local ONNX models that `irvin init` downloads once.

```bash
pip install irvin
```

```bash
cd your-project
irvin init
export GEMINI_API_KEY="your-key"
```

```python
import asyncio
from pathlib import Path

from irvin import Agent, Provider, Secret, irvin_session


async def main():
    # irvin_session boots the Rust engine under the hood:
    #   - loads SSM compression model
    #   - opens local SQLite for memory, engrams, and audit logs
    #   - starts the LSP pool for your language (auto-detected)
    async with irvin_session(
        workspace=Path("./my-repo"),  # target repository where the agent operates
        budget_usd=2.00,  # stops the loop if exceeded
    ) as session:
        # Index the code graph
        # Build the graph once per session before the agent inspects the repo:
        # stores dependencies, symbols, imports, and call/inherit relationships.
        # Scans Python, JS/TS, Java, Go, Rust
        await session.graph.index_repository()

        # Declare an agent
        coder = Agent(
            session=session,
            provider=Provider.Gemini,
            api_key=Secret.env("GEMINI_API_KEY"),
            model="gemini-3.8-flash",
            name="ada",  # human-readable ID for logs and events
            budget_usd=0.50,  # per-agent cap (cannot exceed session budget)
        )

        # Run an autonomous loop and observe
        # Executes: Plan → edit → LSP validate → Guardian check → Risk score → Sandbox verify → commit
        # On failure, the Healer attempts self-correction up to max_iterations or until verify_command passes.
        loop = coder.as_loop(
            max_iterations=10,  # max iterations before aborting
            threshold=85,  # minimum score (0-100) to count as solved
            verify_command="pytest tests/ -q",  # command that must pass in the sandbox
            auto_commit=True,  # auto-commit upon convergence
        )

        # Iterate until convergence or failure
        report = await loop.run("Refactor PaymentGateway to support Stripe webhooks")
        print(f"✅ Converged: {report.success} | Score: {report.best_score}/100")


asyncio.run(main())
```

Behind the scenes, Guardian blocks unsafe patterns like secrets and `.unwrap()` before they reach disk; LSP verifies that no compiler errors are introduced; the Risk engine evaluates blast radius against the code graph and flags high-impact changes; the Healer loops inside a kernel-level sandbox until `pytest` exits cleanly; and the Changelog writes an audit-ready narrative description of the change for the PR.

Twenty-four runnable end-to-end examples ship with the SDK under [`example/`](example/README.md).

### 🔌 Plug into your editor with MCP

The fastest way to see I.R.V.I.N work is to expose its full toolbelt, Memory, Engrams, Guardian, Historian, Search, Risk, Sandbox, to Cursor, Claude Desktop, Cline, or any Model Context Protocol client over stdio:

```json
{
  "mcpServers": {
    "irvin": {
      "command": "irvin-mcp",
      "args": ["/path/to/your/project/.irvin.json"]
    }
  }
}
```

No daemon, no cloud, no extra accounts. Your editor talks to the same engine your CI runs, so local intuition carries over to production workflows.

---

<a id="pillars" name="pillars"></a>
## 🏛️ The Four Pillars

Every subsystem in I.R.V.I.N exists to guarantee one of these. No exceptions.

### 🛡️ Pillar 1 · Trust Before Write

No agent change reaches disk without passing four validation gates. Persistent policy rules live in YAML and can be learned from memory; diffs are rejected fail-closed by default; blast radius is evaluated before merging; and verification runs inside a kernel-level sandbox.

```python
from irvin.guardian import GuardianRule

# Persistent policy rule (regex, AST, or learned from memory)
await session.guardian.add_rule(GuardianRule(
    id="no-unwrap",
    description="Blocks .unwrap() in Rust to prevent panics in production",
    severity="error",
    pattern={"type": "regex", "pattern": r"\.unwrap\(\)"},
    file_glob="*.rs",
))

# Validate a proposed diff, fail-closed by default
result = await session.guardian.validate_diff(diff_text)
assert result.is_safe, result.guardian_violations

# Evaluate blast radius before merging
assessment = await session.risk.evaluate(
    "src/pricing.py", modified_lines=[12, 13]
)
if assessment.approval_required:
    await escalate_to_human(assessment)

# Execute the verification inside a kernel-level sandbox
sandbox_result = await session.sandbox.execute(
    command="pytest", args=["tests/", "-q"], timeout_secs=15,
)
```

The practical consequence is that every autonomous commit carries a verifiable chain of Guardian rules, LSP diagnostics, risk scores, and sandbox exit codes. Zero broken merges, and a complete chain of evidence ready for auditors.

---

### 🧠 Pillar 2 · Persistent Cognitive State

Agents remember across sessions, teammates, and quarters. Long-term semantic memory is scoped by file, priority, and tags. Biological memory carries emotional valence and decays on Ebbinghaus curves unless reinforced. SSM recurrent compression carries hidden state between calls so you stop resending full conversation history.

Together, the Engram and SSM subsystems consistently outperform generic RAG pipelines on the same codebases, retrieval precision is measurably higher, context contamination is near zero, and recall stays relevant even after months of accumulated state.

```python
# Long-term semantic memory (scoped by file, priority, tags)
await session.memory.index(
    content="Always prefer dataclasses over TypedDict in this repo",
    priority="high",
    tags=["style", "python"],
    explanation="User rejected TypedDict during review on 2026-09-14",
)

# Biological memory with emotional valence and Ebbinghaus decay
await session.engram.store(
    content="Running full test suite unasked wastes twenty minutes",
    valence=-0.7,
    importance=0.85,
)

# Recall with emotional context, filters by valence affinity
results = await session.engram.recall(
    query="user preferences about testing",
    top_k=10,
    emotional_context=-0.7,
)

# SSM recurrent compression carries hidden state between calls
compressed = await session.compress(messages=long_conversation)
print(f"Saved {compressed['tokens_saved']} tokens "
      f"at {compressed['integrity_score']:.0%} integrity")
```

Your agent's 100th commit is materially better than its first. Lower token spend, and architectural decisions that actually persist between sessions.

---

### 🔄 Pillar 3 · Self-Healing Execution

Agents diagnose, patch, and verify their own failures. A single agent heals stacktraces through its built-in healer subsystem; bounded autonomous loops iterate until a verification command passes or the iteration budget runs out; multi-agent tournaments with a blind cross-provider judge resolve hard problems in parallel when you need more than one perspective.

```python
# Capture a traceback → heal → verify → commit
fix = await coder.heal(
    error_message="TypeError: 'NoneType' object is not iterable at auth.py:42",
    verify_command="pytest tests/test_auth.py -q",
    max_attempts=3,
)
print(f"Resolved: {fix['resolved']} in {fix['attempts_made']} attempts")

# Multi-agent tournament with a blind cross-provider judge
from irvin.swarm import AgentSpec, JudgeSpec

agents = [
    AgentSpec(
        id="oai", 
        role="backend", 
        provider=Provider.OpenAI,
        model="gpt-6.2-astra", 
        seeds=["PaymentGateway"]
    ),
    AgentSpec(
        id="ant", 
        role="backend", 
        provider=Provider.Anthropic,
        model="claude-sonnet-5.5", 
        seeds=["PaymentGateway"]
    ),
]

judge = JudgeSpec(
    provider=Provider.Gemini, 
    max_rounds=3, 
    use_llm_judge=True
)

result = await session.swarm.orchestrate(
    goal="Optimize N+1 query in PaymentGateway",
    agents=agents,
    judge=judge,
)
```

Failed iterations are routed through the same agent's healer automatically. The loop stops only when the verification command exits cleanly or the iteration budget runs out. Less engineering time spent reviewing PRs that fail CI.

---

### 🕸️ Pillar 4 · Structural Intelligence

Agents understand your code the way a senior engineer would. The universal code graph is indexed once and queried for dependencies, callers, and blast radius. Hybrid search combines BM25 lexical matching with vector similarity and graph expansion. The historian answers natural-language questions about your Git timeline.

```python
# Index the repository (Python, JS/TS, Java, Go, Rust, Vue + regex fallback)
count = await session.graph.index_repository(extensions=["py", "rs", "ts"])

# Trace dependencies from any symbol
nodes = await session.graph.query(seeds=["PaymentGateway"], depth=2)

# Hybrid search BM25 + vectors + graph expansion
hits = await session.search.hybrid_search(
    query="secure command execution",
    top_k=5,
    alpha=0.7,   # 70% semantic, 30% keyword
    depth=2,     # expand 2 levels in the code graph
)

# Ask natural-language questions about your Git timeline
history = await session.historian.query_narrative(
    "How did authentication evolve?", top_k=10,
)
print(history.narrative)
```

Agents reason about impact through the code graph instead of grepping. Safer changes on large repositories thanks to real dependency and blast-radius analysis.

---

## 🆚 Why I.R.V.I.N

Generic agents and thin LLM wrappers give you a chat completion. I.R.V.I.N gives you an audit trail.

| Problem | For the engineer | For the engineering leader |
| :--- | :--- | :--- |
| Agent commits break `main` | 🛡️ Guardian + Sandbox catches unsafe patterns before disk | 🚦 Risk engine gates high blast-radius changes behind human approval |
| Agent forgets past decisions | 🧠 Persistent cognitive state scoped to files and teams | 📉 Lower re-work cost, knowledge compounds across quarters |
| Context window blows up | 🧬 SSM recurrent compression carries hidden state | 💸 Lower token spend per workflow |
| Agent hallucinates imports | 🔬 LSP pre-validation blocks compiler errors | 🟢 Cleaner CI runs across the team |
| Agent PRs fail CI | 🧪 Healer auto-fixes in sandbox before pushing | ⏱️ Less review time on failed PRs |
| Can't audit what the agent did | 📝 Changelog + Historian narrative per commit | 🔎 Full audit trail in SQLite / OTLP for compliance |
| Works on toy repos, breaks on ours | 🕸️ Universal code graph understands YOUR dependencies | 📦 Works on monorepos, not just demos |
| No cost guardrails | 🔌 8 providers + custom endpoints, swappable at runtime | 💰 Hard `budget_usd` cap per session and per agent |
| Vendor-locked to one LLM | 🛠️ Single `Provider` enum for every vendor | 🧭 No vendor lock-in, swap models at runtime |
| Secrets and auth handling | 🔑 OS keychain + env fallback for CI | 🛡️ GitHub App auth, no PATs ever stored |

---

## 🔒 Performance, Security & Architecture

### Providers

The SDK talks to OpenAI, Anthropic, DeepSeek, OpenRouter, Qwen, Ollama, Gemini, and any OpenAI-compatible endpoint through a single `Provider` enum. The engine uses each provider's native API internally for optimal performance and feature support. Credentials are never hardcoded: `Secret.env()`, `Secret.keyring()`, `Secret.path()`, and `Secret.literal()` cover CI pipelines, desktop apps, Docker secrets, and throwaway scripts respectively, and the engine masks them from telemetry and logs automatically.

```python
# Local Ollama
local = Agent(
    session=session,
    provider=Provider.Ollama,
    api_key=Secret.literal("not-needed"),
    model="llama3.1:70b",
    base_url="http://localhost:11434/v1",
    name="local-llama",
)
```

**Supported providers (as of December 2026):**

| Provider | Model | Use case |
| :--- | :--- | :--- |
| Google Gemini | `gemini-3.8-flash` | Fast, cost-effective coding agent |
| OpenAI | `gpt-6.2-astra` | Frontier reasoning and complex refactors |
| Anthropic | `claude-sonnet-5.5` | Balanced performance and safety |
| DeepSeek | `deepseek-coder-v3` | Specialized code generation |
| Qwen | `qwen-2.5-coder-72b` | Open-source alternative |
| Ollama | `llama3.1:70b` | Local, private execution |
| OpenRouter | Any | Multi-model routing |
| Custom | OpenAI-compatible | Self-hosted endpoints |

Use whichever model your provider exposes, I.R.V.I.N is model-agnostic.

### Measured Performance

Run `irvin doctor` against your own workspace. On typical hardware, indexing 10k files takes around 30 seconds; Guardian validation averages 50 ms; hybrid search responds in roughly 150 ms; LSP apply and validate completes in about 300 ms; SSM compression runs at 200 ms while preserving over 95% semantic integrity; a three-iteration autonomous loop with Tier 2 sandbox and healer finishes in roughly 2 minutes; and the local ONNX models take up about 600 MB of disk.

### Security and Auditability

The sandbox offers three Linux isolation tiers—namespaces, Landlock, and seccomp BPF—plus a portable WASM runtime via Wasmtime. RBAC ships with `admin`, `developer`, `ci`, and `readonly` roles under an admin-by-default model suited for single-user setups. GitHub integration uses App-based authentication so no personal access tokens are stored or transmitted, and secrets are read from the OS keychain (macOS, Windows, Linux) with environment-variable fallbacks for headless CI.

Every LLM call, diff, risk score, and heal attempt is persisted locally to SQLite, and Prometheus metrics are always available on `/metrics` in Core. Commercial Pro and Enterprise licenses unlock external OpenTelemetry (`OTLP`) export alongside multi-agent orchestration and team-scale features (see [Open-Core & Licensing](#-open-core--licensing) for the complete breakdown).

```python
session.security.assign_role("ci-bot", "readonly")
session.security.check_permission("ci-bot", "git_write")  # raises if denied
```

---

## 💼 Open-Core & Licensing

The Core engine is MIT-licensed and free for individual developers and local workflows. You can run **single-agent loops, Guardian rules, blast-radius analysis, the kernel sandbox, memory, and the MCP server** locally at native speed with **zero external telemetry**—including up to **200 premium LLM requests per day**.

The Free tier includes soft quotas on select advanced subsystems:

* **Skill Synthesis:** Up to 50 skills (unlimited in Pro)
* **Healer:** Up to 10 self-correction attempts per session (unlimited in Pro)
* **Graph Analysis:** Up to 10,000 nodes per query (unlimited in Pro)
* **Autonomous Loops & Swarm:** Fully unlocked in Free, sharing the 200-request daily budget

To let teams test Pro workflows in staging or CI, `Parallel LSPs`, `Speculative Compression`, and `OTLP` export are **hard-gated** behind a Pro license. You can run them unrestricted during a **14-day evaluation trial**, after which you'll need an offline license key.

| Tier | License | Built for | What you get |
| --- | --- | --- | --- |
| **Core** | **MIT** (Free) | Individual developers | Full Rust engine, single-agent `Loop`, Guardian, Risk, Sandbox, Memory, Engrams, Historian, MCP, SQLite audit, Git, Changelog, Swarm & Healer (with soft quotas), and **200 premium requests/day**. Includes a **14-day trial** of Pro features. |
| **Pro** | Commercial Subscription | Production teams & CI/CD | Everything in Core with **unlimited premium requests** and **no quotas** on Skills, Healer, or Graph Analysis, plus `Parallel LSPs`, `Speculative Compression`, and `OTLP` telemetry export. |
| **Enterprise** | Custom | Regulated organizations | Everything in Pro, plus on-prem/air-gapped deployment, a centralized RBAC & policy control plane, custom model hosting, and dedicated SLA support. |

```bash
# Activate a signed offline license key
irvin license activate <key>
irvin license status
```

---

## 📚 Documentation, Troubleshooting & Community

### Common Issues

<details>
<summary><b>"Error: Invalid LLM API key"</b></summary>

```bash
echo $GEMINI_API_KEY
export GEMINI_API_KEY="your-key-here"
```

</details>

<details>
<summary><b>"Agent can't find my code"</b></summary>

```bash
ls -la .irvin.json   # must exist at workspace root
irvin init           # reinitialize if missing
# or pin explicitly:
export IRVIN_WORKSPACE_PATH=/opt/app
```

</details>

<details>
<summary><b>"Sandbox failed with permission error"</b></summary>

Inside Docker without `--privileged`, disable the kernel sandbox:

```json
{ "sandbox_disabled": true }
```

</details>

<details>
<summary><b>"LSP timeout"</b></summary>

Install the language server for your stack:

| Language | Server |
| :--- | :--- |
| Python | `pip install pyright` |
| Rust | `rustup component add rust-analyzer` |
| TypeScript | `npm install -g typescript-language-server` |

</details>

→ **[Full troubleshooting guide](docs/troubleshooting.md)**

### Documentation Index

| Guide | Description |
| :--- | :--- |
| [Quickstart](#-quickstart) | First agent in 60 seconds |
| [Engine](docs/engine.md) & [Session](docs/session.md) | Runtime lifecycle |
| [Agents](docs/agent.md) | Bind LLMs to sessions |
| [Loops](docs/loops.md) & [Swarms](docs/swarm.md) | Autonomous and multi-agent workflows |
| [Guardian](docs/guardian.md) & [Risk](docs/risk.md) | Safety enforcement |
| [Memory](docs/memory.md) & [Engrams](docs/engram.md) | Long-term state |
| [MCP](docs/mcp.md) & [MCP Server](docs/mcp_server.md) | Cursor / Claude Desktop |
| [Security](docs/security.md) | RBAC, keychain, sandbox |
| [Examples](example/README.md) | 24 runnable demos |

<a id="roadmap" name="roadmap"></a>
### Roadmap

We ship in public. Short-term work focuses on adoptability and the Core experience, new language parsers for the universal code graph, sandbox and LSP speed improvements, CI/CD integrations with GitHub Actions and GitLab CI, and a local traceability dashboard. Medium-term efforts move into teams and the control plane, a multi-team control plane for shared Guardian rules and architectural memory, history-based policy learning per repository, and a self-hosted Kubernetes operator. Long-term, the focus shifts to enterprise and compliance, advanced governance controls and readiness for enterprise compliance frameworks including SOC 2 Type II, ISO 27001, and a HIPAA path in dedicated deployments.

---

## 🙏 Built With

<p align="center">
  <a href="https://tree-sitter.github.io/">tree-sitter</a> ·
  <a href="https://onnxruntime.ai/">ONNX Runtime</a> ·
  <a href="https://tokio.rs/">tokio</a> ·
  <a href="https://github.com/state-spaces/mamba">Mamba SSM</a> ·
  <a href="https://wasmtime.dev/">Wasmtime</a> ·
  <a href="https://huggingface.co/microsoft/deberta-v3-small">DeBERTa-v3-small</a> ·
  <a href="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2">all-MiniLM-L6-v2</a> ·
  <a href="https://libgit2.org/">libgit2</a>
</p>

---

## 📜 License

**Dual-licensed.** The Core engine is open-source software licensed under the [MIT License](./LICENSE). Commercial Pro and Enterprise features are governed by our Commercial License and require a valid offline license key after the 14-day evaluation period. See [Open-Core & Licensing](#-open-core--licensing) for full tier details.

---

<p align="center">
  <b>Made with 🦀 by the IntelliDeep Labs</b>
  <br><br>
  <a href="docs/index.md">📚 Docs</a> ·
  <a href="mailto:intellideeplabs@gmail.com">✈️ Contact & Support</a> ·
  <a href="https://github.com/intellideep/irvin">⭐ Star us</a>
</p>

<p align="center">
  <a href="https://github.com/intellideep/irvin/stargazers">
    <img src="https://img.shields.io/github/stars/intellideep/irvin?style=social" alt="Stars">
  </a>
</p>
