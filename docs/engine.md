# Engine

The Irvin engine is the runtime core. It boots every subsystem (graph, LSP, memory, search, guardian, sandbox, telemetry, stats, and more) and owns their lifecycle.

You create one engine per session. Everything else plugs into it.

---

### 1. Create an engine

```python
import asyncio
from irvin._engine import create_engine

async def main():
    engine = await create_engine()
    print("Engine is up.")

asyncio.run(main())
```

The engine finds your `.irvin.json` file, resolves every path to its absolute form, and boots. No extra configuration is required.

### 2. Prefer the session helper

For real work, use `irvin_session`. It wraps the engine in a context manager and shuts it down for you automatically.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        health = session.health()
        print(health["status"])  # outputs: "running"

asyncio.run(main())
```

### 3. Let it clean up

The engine shuts down automatically when the `async with` block exits. This happens even if your code crashes.

## Workspace discovery

The engine needs a workspace. This is the root folder of your project.

It finds the workspace by walking up the directory tree from your current working directory, looking for a `.irvin.json` marker file.

```text
/home/you/project/subdir/      <- you run Python here
/home/you/project/             <- has .irvin.json (FOUND)
/home/you/
/
```

Override the search by passing a path:

```python
engine = await create_engine(workspace_path="/home/you/project")
```

Or pin it with an environment variable:

```bash
export IRVIN_WORKSPACE_PATH=/home/you/project
```

> 🟢 **Tip:** Run `irvin init` once in your repository root. It creates `.irvin.json` and the `.irvin/` folder so discovery never fails.

## Configuration precedence

Every setting goes through a strict four-level chain. Higher rows always win.

| Priority | Source | Example |
| :--- | :--- | :--- |
| 1 (Highest) | Keyword argument | `create_engine(enable_lsp=False)` |
| 2 | `.irvin.json` file | `{"enable_lsp": false}` |
| 3 | Environment variable | `IRVIN_ENABLE_LSP=0` |
| 4 (Lowest) | Built-in default | `enable_lsp=True` |

This rule applies to every parameter: `models_path`, `repo_path`, `redis_url`, `enable_lsp`, `sandbox_disabled`, `session_budget_usd`, and `subsystems`.

## What happens when the file is missing?

The engine walks all the way up the directory tree looking for `.irvin.json`. When it reaches the filesystem root without finding one, it falls back silently to the directory where you ran Python.

This is usually fine for quick scripts and one-off REPL sessions, but in CI/CD pipelines, Docker containers, or background daemons you should **always pin the workspace explicitly**:

```bash
# Recommended: pin via environment variable
export IRVIN_WORKSPACE_PATH=/opt/app
```

```python
# Or pass it directly to create_engine
engine = await create_engine(workspace_path="/opt/app")
```

> 🟡 **Warning:** When the engine falls back to the current working directory and you run Python from `/tmp` or your home folder, subsystems like Memory, Search, and Historian will index the wrong location. Always verify the resolved workspace with `engine.workspace_path` in production code.

## Environment variables

The engine reads these directly from your environment. Keyword arguments still override them.

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `IRVIN_WORKSPACE_PATH` | Force a workspace root | Auto-discover |
| `IRVIN_MODELS_PATH` | ONNX models folder | `<workspace>/.irvin/models` |
| `IRVIN_PROJECT_PATH` | Source repository root | Workspace path |
| `IRVIN_REDIS_URL` | Redis connection string | `memory://` |
| `IRVIN_ENABLE_LSP` | Turn LSP on or off | `true` |
| `IRVIN_SANDBOX_DISABLED` | Turn off kernel-level sandbox | `false` |
| `IRVIN_SUBSYSTEMS_CONFIG` | JSON blob for subsystem tuning | `None` |

Boolean variables accept `1`, `true`, `yes`, or `on` (in any case) as true. Everything else evaluates to false.

```bash
export IRVIN_ENABLE_LSP=false
export IRVIN_REDIS_URL=redis://localhost:6379/0
```

## Advanced environment variables

Beyond the core variables in the table above, the Rust runtime reads these directly from the environment. They are **process-scoped** and cannot be overridden through `create_engine()` or `.irvin.json`.

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `IRVIN_MODELS_URL` | CDN base URL for downloading ONNX models. Useful for air-gapped environments pointing at an internal mirror. | Built-in mirror |
| `IRVIN_TELEMETRY_PORT` | HTTP port exposed by the Prometheus metrics endpoint. | `9090` |
| `IRVIN_OTLP_ENDPOINT` | OpenTelemetry collector URL for trace and span export. | `None` (disabled) |
| `IRVIN_OTLP_PROTOCOL` | Wire protocol for OTLP export. One of `grpc` or `http`. | `grpc` |
| `IRVIN_LOG_LEVEL` | Rust tracing log level. One of `trace`, `debug`, `info`, `warn`, `error`. | `info` |
| `IRVIN_LOG_FORMAT` | Log output format. `text` for human-readable, `json` for structured logging in Kubernetes. | `text` |
| `IRVIN_PROXY_URL` | HTTP proxy for all outbound LLM API calls. Required in corporate networks with egress restrictions. | `None` |

### When to use these

These variables are intended for **Docker, Kubernetes, and CI/CD environments** where you cannot bake configuration into a file or pass keyword arguments:

```yaml
# kubernetes deployment example
env:
  - name: IRVIN_WORKSPACE_PATH
    value: /opt/app
  - name: IRVIN_OTLP_ENDPOINT
    value: http://otel-collector.monitoring:4317
  - name: IRVIN_OTLP_PROTOCOL
    value: grpc
  - name: IRVIN_LOG_FORMAT
    value: json
  - name: IRVIN_LOG_LEVEL
    value: info
  - name: IRVIN_TELEMETRY_PORT
    value: "9090"
  - name: IRVIN_PROXY_URL
    value: http://corp-proxy:8080
```

> 🟢 **Tip:** For local development, stick with the core variables in `.irvin.json`. Reserve the advanced variables for production deployment manifests.

## Budget guardrails

The `session_budget_usd` parameter caps total LLM spend for the entire session. It must be a positive number.

```python
# Correct
engine = await create_engine(session_budget_usd=5.00)

# Raises ValueError
engine = await create_engine(session_budget_usd=0)
engine = await create_engine(session_budget_usd=-1.5)
```

> 🔴 **Danger:** A zero or negative budget raises `ValueError` at boot time. It does not wait until you burn tokens. Catch this misconfiguration early.

## Subsystem tuning

Pass complex configuration to underlying subsystems (LSP, memory, search, circuit breakers) using the `subsystems` dictionary or the `IRVIN_SUBSYSTEMS_CONFIG` environment variable.

```python
import asyncio
from irvin._engine import create_engine

async def main():
    custom_subsystems = {
        "memory": {"max_entries": 10000},
        "search": {"bm25_weight": 0.6}
    }
    
    engine = await create_engine(subsystems=custom_subsystems)
    print("Engine tuned and booted.")

asyncio.run(main())
```

If the environment variable contains malformed JSON, the engine raises `ValueError` immediately.

### Runtime tuning via the session

Once the engine is running, you can read and update the subsystems configuration without restarting:

```python
async with irvin_session() as session:
    # Read the effective configuration
    current = session.get_subsystems_config()
    print(current["lsp"]["spawn_timeout_secs"])
    
    # Update at runtime
    session.set_subsystems_config({
        "lsp": {"spawn_timeout_secs": 60},
        "memory": {"max_entries": 20000}
    })
```

## The `.irvin.json` file

When you run `irvin init`, the engine creates this file at your workspace root. Most developers never need to edit it manually, but the full schema is documented below for advanced tuning.

### Complete schema

```json
{
  "version": 1,
  "original_path": "/home/you/project",
  "workspace_hash": "a1b2c3d4e5f6...",
  "workspace_id": "my-project-prod",
  "git_enabled": true,
  "auto_save": false,
  "verify_command": "pytest tests/ -q",
  "models_path": "/home/you/project/.irvin/models",
  "redis_url": "redis://localhost:6379/0",
  "sandbox_disabled": false,
  "enable_lsp": true,
  "session_budget_usd": 5.00,
  "subsystems": {
    "memory": { "max_entries": 50000 },
    "search": { "bm25_weight": 0.5 },
    "lsp": { "spawn_timeout_secs": 30 },
    "sandbox": { "default_max_memory_bytes": 536870912 }
  }
}
```

### Field reference

| Field | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `version` | `int` | Yes | `1` | Schema version. Do not change manually. |
| `original_path` | `str` | Auto | | Absolute path to the workspace root. Set by `irvin init`. |
| `workspace_hash` | `str` | Auto | | SHA-256 of the path. Used for cache isolation between workspaces. |
| `workspace_id` | `str` | No | Derived from hash | Logical identifier for multi-tenant dashboards and telemetry grouping. |
| `git_enabled` | `bool` | No | `true` | Auto-detected from the presence of a `.git` directory. |
| `auto_save` | `bool` | No | `false` | Auto-commit agent changes. Keep `false` for human review workflows. |
| `verify_command` | `str` | No | `null` | Default shell command for the healer and loop workflows (e.g., `"pytest tests/ -q"`). |
| `models_path` | `str` | No | `<workspace>/.irvin/models` | Where ONNX models are downloaded on first run. |
| `redis_url` | `str` | No | `memory://` | Redis DSN. Use `memory://` for the in-process store (single-session use). |
| `sandbox_disabled` | `bool` | No | `false` | Disable kernel-level sandbox. Required in Docker without `--privileged`. |
| `enable_lsp` | `bool` | No | `true` | Boot the Language Server Protocol pool on engine start. |
| `session_budget_usd` | `float` | No | `null` | Hard cap on total LLM spend per session. Must be positive when provided. |
| `subsystems` | `dict` | No | `null` | Nested tuning for memory, search, LSP, sandbox, and circuit breakers. |

### The `subsystems` dictionary

The `subsystems` field accepts a nested dictionary with per-component configuration. Every key is optional; missing keys fall back to built-in defaults.

```json
{
  "subsystems": {
    "memory": {
      "max_entries": 50000,
      "embedding_model": "all-MiniLM-L6-v2"
    },
    "search": {
      "bm25_weight": 0.5,
      "vector_weight": 0.5,
      "max_chunks_per_file": 50
    },
    "lsp": {
      "spawn_timeout_secs": 30,
      "max_servers": 8
    },
    "sandbox": {
      "disabled": false,
      "default_max_memory_bytes": 536870912,
      "default_max_processes": 64,
      "default_max_cpu_time_secs": 30,
      "tmp_base": "/tmp",
      "allow_unsafe_fallback": false
    },
    "circuit_breakers": {
      "failure_threshold": 5,
      "recovery_timeout_secs": 30
    }
  }
}
```

> 🟡 **Warning:** The `subsystems` dictionary is validated strictly. Unknown keys or wrong types raise `IrvinConfigError` at engine boot. When in doubt, start with the defaults and tune one subsystem at a time.

### The `workspace_id` field

By default, the engine derives `workspace_id` from the `workspace_hash`. Override it when you need a stable, human-readable identifier for:

- **Multi-tenant dashboards:** Group telemetry and stats by logical project rather than filesystem path.
- **Cross-machine continuity:** The same project checked out on different machines keeps the same `workspace_id`.
- **Audit trails:** Tag changelog and historian entries with a meaningful project name.

```json
{
  "workspace_id": "acme-backend-prod"
}
```

## Common errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `ImportError: The Irvin Rust extension could not be loaded` | Native module is missing. | Run `maturin develop --release` in your terminal. |
| `ValueError: session_budget_usd must be a positive amount` | Budget is zero or negative. | Pass a number greater than 0, or omit the argument. |
| `ValueError: IRVIN_SUBSYSTEMS_CONFIG contains invalid JSON` | Malformed environment variable. | Validate your JSON string with `python -m json.tool`. |
| `IrvinConfigError: Models directory not found` | `.irvin/models` folder is missing. | Run `irvin init` in your workspace root, or set `models_path` explicitly. |
| `IrvinConfigError: Invalid subsystems configuration` | Unknown key or wrong type in `subsystems` dict. | Check the subsystems schema above and remove unsupported keys. |
| Engine boots but LSP tools fail | LSP is disabled or language server is missing. | Set `IRVIN_ENABLE_LSP=true` and install the language server for your stack. |
| Engine falls back to wrong workspace | No `.irvin.json` found in any parent directory. | Pin `IRVIN_WORKSPACE_PATH` or pass `workspace_path` to `create_engine`. |

## Full Reference

### `create_engine()`

```python
async def create_engine(
    workspace_path: str | None = None,     # Force workspace root
    models_path: str | None = None,        # ONNX models location
    repo_path: str | None = None,          # Source repo location
    redis_url: str | None = None,          # Redis DSN
    workspace_id: str | None = None,       # Logical workspace ID
    enable_lsp: bool | None = None,        # Toggle LSP pool
    sandbox_disabled: bool | None = None,  # Turn off kernel sandbox
    session_budget_usd: float | None = None,  # Spend cap (USD)
    subsystems: dict | None = None,        # Subsystem overrides
) -> IrvinEnginePy
```

Returns an initialized `IrvinEnginePy`. Always call `await engine.shutdown()` when done, or use the `irvin_session` context manager to handle it automatically.

### `irvin_session()`

The preferred entry point. Wraps `create_engine` in an async context manager that guarantees shutdown.

```python
@asynccontextmanager
async def irvin_session(
    workspace: str | Path | None = None,       # Workspace root (str or Path)
    models_path: str | Path | None = None,     # ONNX models location
    subsystems: dict[str, Any] | None = None,  # Subsystem overrides
    budget_usd: float | None = None,           # Session spend cap (USD)
) -> AsyncIterator[IrvinSession]
```

> 🟢 **Tip:** `irvin_session` accepts both `str` and `pathlib.Path` for `workspace` and `models_path`, unlike `create_engine` which only accepts strings. The budget parameter is named `budget_usd` here (not `session_budget_usd`).

### `IrvinSession` helpers

| Method / Property | Sync / Async | Purpose |
| :--- | :--- | :--- |
| `session.health()` | **Sync** | Full engine health snapshot with subsystem flags |
| `session.metrics` | **Sync** (property) | Session-wide usage counters |
| `session.get_subsystems_config()` | **Sync** | Effective subsystem configuration |
| `session.set_subsystems_config(config)` | **Sync** | Runtime configuration update |
| `session.compress(messages, session_id)` | Async | ONNX context compression |
| `session.lsp`, `session.git`, etc. | **Sync** (properties) | Cached API instances for each subsystem |

```python
async with irvin_session() as session:
    health = session.health()
    config = session.get_subsystems_config()
    metrics = session.metrics
    
    compressed = await session.compress(messages)
    status = await session.git.status()
```

## Production checklist

Before you deploy your integration to production, verify these items:

### Workspace and configuration
* [ ] You pinned the workspace path using `IRVIN_WORKSPACE_PATH` or an explicit `workspace_path` argument.
* [ ] You ran `irvin init` so `.irvin.json` and `.irvin/models` exist at the workspace root.
* [ ] You set a meaningful `workspace_id` when running multiple projects on the same host.
* [ ] You set a hard `session_budget_usd` to prevent runaway API costs.

### Subsystems and tuning
* [ ] You configured a persistent `IRVIN_REDIS_URL` instead of the default in-memory store for multi-session deployments.
* [ ] You verified the `subsystems` dictionary (when provided) contains only supported keys and valid types.
* [ ] You set `sandbox_disabled=true` only in Docker containers without `--privileged` flags.
* [ ] You installed the language servers required by your stack (`pyright`, `rust-analyzer`, etc.) and set `enable_lsp=true`.

### Observability
* [ ] You configured `IRVIN_OTLP_ENDPOINT` to export traces to your OpenTelemetry collector.
* [ ] You set `IRVIN_LOG_FORMAT=json` for structured logging in Kubernetes.
* [ ] You exposed `IRVIN_TELEMETRY_PORT` to your Prometheus scraper.

### Lifecycle
* [ ] You wrapped your engine calls in `irvin_session` to guarantee cleanup on crashes.
* [ ] You verified the Rust extension is compiled for your target architecture.
* [ ] You set `IRVIN_PROXY_URL` when running behind a corporate egress proxy.

## What to read next

* [Session API](session.md): Learn how to use the engine through the ergonomic `irvin_session` wrapper and discover every subsystem property.
* [Agents](agent.md): Bind an LLM provider to the engine and run autonomous workflows.
* [CLI Reference](cli.md): Explore `irvin init`, `irvin doctor`, and `irvin health` — the command-line counterparts to the engine bootstrap.
* [Telemetry API](telemetry.md): Push live engine health and Prometheus metrics from the subsystems booted here.
* [License API](license.md): Understand how the engine gates Pro and Enterprise features at boot time.
