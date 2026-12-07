# Exceptions

Every error from the Rust engine and the Python SDK flows through a single hierarchy. You catch `IrvinBaseError` to handle everything, or catch specific subclasses to handle network blips, validation failures, or provider outages.

Every exception carries two properties: `is_retryable` and `category`. Use them to build robust retry loops and clean telemetry dashboards.

## Quickstart

Catch specific errors for known recovery paths, and fall back to the base class for everything else.

```python
import asyncio
from irvin import irvin_session, Agent, Provider, Secret
from irvin.exceptions import (
    IrvinBaseError, 
    IrvinRateLimitError, 
    IrvinTimeoutError,
    IrvinGitHubRateLimitError,
)

async def main():
    async with irvin_session() as session:
        agent = Agent(
            session=session,
            provider=Provider.OpenAI,
            api_key=Secret.env("OPENAI_API_KEY"),
            model="gpt-4o-mini",
        )
        
        try:
            await agent.run("Refactor the auth module")
            
        except IrvinRateLimitError:
            print("Rate limited. Wait 60 seconds and retry.")
            
        except IrvinTimeoutError:
            print("The LLM took too long. Try a smaller prompt.")
            
        except IrvinGitHubRateLimitError:
            print("GitHub API rate limit hit. Backing off 60s.")
            
        except IrvinBaseError as e:
            if e.is_retryable:
                print(f"Transient error ({e.category}). Retrying...")
            else:
                print(f"Fatal error: {e}")

asyncio.run(main())
```

## The Retry Pattern

Do not write custom retry logic for every API call. Build a single wrapper that respects the `is_retryable` flag. This prevents you from burning tokens on validation errors or broken configurations.

```python
import asyncio
from irvin.exceptions import IrvinBaseError

async def run_with_retry(coro, max_attempts=3):
    for attempt in range(1, max_attempts + 1):
        try:
            return await coro
        except IrvinBaseError as e:
            if not e.is_retryable or attempt == max_attempts:
                raise
            
            wait_time = 2 ** attempt
            print(f"Attempt {attempt} failed ({e.category}). "
                  f"Retrying in {wait_time}s...")
            await asyncio.sleep(wait_time)
```

## The Exception Hierarchy

All exceptions inherit from `IrvinBaseError`. The `category` property groups them for logging. The `is_retryable` property tells your code if waiting and trying again makes sense.

### Transient Errors 

These are safe to retry with exponential backoff. The underlying issue usually resolves itself.

| Exception | Category | When it happens |
| :--- | :--- | :--- |
| `IrvinNetworkError` | `network` | DNS failure, dropped connection, socket timeout. |
| `IrvinRateLimitError` | `rate_limit` | You hit the LLM provider's RPM or TPM cap. |
| `IrvinTimeoutError` | `timeout` | The LLM, LSP, or sandbox took too long to respond. |
| `IrvinProviderError` | `provider` | OpenAI or Anthropic returned a 5xx server error. |
| `IrvinStorageError` | `storage` | Redis or SQLite locked, full, or unreachable. |
| `IrvinLspError` | `lsp` | The language server crashed or timed out. |
| `IrvinMemoryError` | `memory` | The vector index or engram store failed to write. |
| `IrvinStreamError` | `stream` | The SSE or chunked response dropped mid-stream. |
| `IrvinLlmError` | `llm` | LLM chat completion or streaming failure. |
| `IrvinSkillError` | `skill` | Skill synthesis or recall failure. |
| `IrvinGitHubError` | `github` | Generic GitHub API failure. |
| `IrvinGitHubAccessError` | `github_access` | GitHub repository access denied or not found. |
| `IrvinGitHubAuthError` | `github_auth` | GitHub App authentication failure. |
| `IrvinGitHubRateLimitError` | `github_rate_limit` | GitHub API secondary rate limit exceeded. |

### Permanent Errors (Not Retryable)

Retrying these will only waste time and tokens. Fix the root cause instead.

| Exception | Category | When it happens |
| :--- | :--- | :--- |
| `IrvinValidationError` | `validation` | You passed an empty string, negative budget, or bad JSON. |
| `IrvinConfigError` | `config` | Malformed `.irvin.json` or missing required fields. |
| `IrvinGuardianError` | `guardian` | Your diff violated a regex or AST security rule. |
| `IrvinLicenseError` | `license` | Your Pro license expired or hardware fingerprint changed. |
| `IrvinSandboxError` | `sandbox` | The kernel blocked a syscall or the jail failed to mount. |
| `IrvinNotInitializedError` | `not_initialized` | You called a tool after the session shut down. |
| `IrvinFeatureDisabledError` | `feature_disabled` | You tried to use Swarm or Skills on a Free tier license. |
| `IrvinSwarmError` | `swarm` | Multi-agent orchestration failed or license gate blocked. |
| `IrvinModelError` | `model` | ONNX model loading or initialization failure. |
| `IrvinInferenceError` | `inference` | Runtime inference failure during model execution. |
| `IrvinCompressionError` | `compression` | Context compression pipeline failure. |
| `IrvinInternalError` | `internal` | Unexpected internal error. |

### Workflow Exceptions

These are raised directly by the Python layer before any engine call. They do not inherit from `IrvinBaseError`.

| Exception | Source | When it happens |
| :--- | :--- | :--- |
| `AgentBuildError` | `irvin.agent` | Agent constructor validation failed (bad sampling params, missing `base_url`, malformed `body_template`). |
| `SwarmRuntimeError` | `irvin.agent` | Swarm execution failed, was cancelled, or ended without a completion event. |
| `LoopRuntimeError` | `irvin.loops` | Loop execution failed, healer exhausted, or explicit cancellation. |

> 🟢 **Tip:** Send the `e.category` string directly to your observability platform (Datadog, Sentry, Prometheus). It creates instant, clean dashboards without regex parsing on error messages.

## Mapping Generic Errors

Sometimes third-party libraries raise generic Python errors (`OSError`, `ValueError`, `TimeoutError`). Use `map_error` to translate them into the Irvin hierarchy before they bubble up to your agents.

```python
from irvin.exceptions import map_error, IrvinBaseError

def read_config_file(path: str):
    try:
        with open(path) as f:
            return f.read()
    except Exception as e:
        # Translates FileNotFoundError to IrvinStorageError
        # Translates TimeoutError to IrvinTimeoutError
        raise map_error(e, context="config read")
```

The mapper checks for errors in this exact order:

1. **Timeouts** (`TimeoutError`, `"timeout"` in message) → `IrvinTimeoutError`
2. **Network** (`ConnectionError`, DNS, socket keywords) → `IrvinNetworkError`
3. **File I/O** (`FileNotFoundError`, `PermissionError`, `IOError`) → `IrvinStorageError`
4. **Validation** (`ValueError`, `TypeError`, `"invalid"` keyword) → `IrvinValidationError`
5. **JSON** (serialize/deserialize failures) → `IrvinInternalError`
6. **Default** (anything else) → `IrvinInternalError`

## Handling GitHub Rate Limits

GitHub enforces both primary and secondary rate limits. When a swarm hits the GitHub API too aggressively, catch `IrvinGitHubRateLimitError` and back off with a longer delay than you would for LLM rate limits.

```python
from irvin.exceptions import IrvinGitHubRateLimitError, IrvinGitHubError

async def create_pr_with_backoff(session, title, body, head, base):
    for attempt in range(5):
        try:
            return await session.github.create_pr(title, body, head, base)
        except IrvinGitHubRateLimitError:
            wait = 60 * (attempt + 1)
            print(f"GitHub rate limit hit. Waiting {wait}s...")
            await asyncio.sleep(wait)
        except IrvinGitHubError as e:
            print(f"GitHub error: {e}")
            raise
```

## Common Mistakes

| Mistake | Why it breaks | Fix |
| :--- | :--- | :--- |
| Catching bare `Exception` | Swallows `KeyboardInterrupt` and system exits, hiding crashes. | Catch `IrvinBaseError` as your broadest net inside the session. |
| Retrying `IrvinValidationError` | Burns time and API tokens on a bug in your own code. | Always check `e.is_retryable` before sleeping and retrying. |
| Using tools outside the context manager | The engine is already shut down, raising `IrvinNotInitializedError`. | Keep all `session.*` calls strictly inside `async with irvin_session()`. |
| Ignoring `IrvinGitHubRateLimitError` | Your swarm gets stuck in an infinite loop hitting the GitHub API. | Catch GitHub-specific rate limits and back off for 60 seconds. |
| Retrying `IrvinLicenseError` | The license vault is corrupted or expired — retries will never succeed. | Alert the operator and stop the workflow. |

## Full Reference

```python
class IrvinBaseError(Exception):
    @property
    def is_retryable(self) -> bool: ...
    @property
    def category(self) -> str: ...

# Network & I/O
class IrvinNetworkError(IrvinBaseError): ...       # retryable=True
class IrvinStorageError(IrvinBaseError): ...       # retryable=True
class IrvinTimeoutError(IrvinBaseError): ...       # retryable=True
class IrvinRateLimitError(IrvinBaseError): ...     # retryable=True

# LLM & Providers
class IrvinProviderError(IrvinBaseError): ...      # retryable=True
class IrvinLlmError(IrvinBaseError): ...           # retryable=True
class IrvinStreamError(IrvinBaseError): ...        # retryable=True

# Models & Inference
class IrvinModelError(IrvinBaseError): ...         # retryable=False
class IrvinInferenceError(IrvinBaseError): ...     # retryable=False
class IrvinCompressionError(IrvinBaseError): ...   # retryable=False

# Codebase & Tools
class IrvinLspError(IrvinBaseError): ...           # retryable=True
class IrvinGuardianError(IrvinBaseError): ...      # retryable=False
class IrvinSandboxError(IrvinBaseError): ...        # retryable=False
class IrvinMemoryError(IrvinBaseError): ...         # retryable=True
class IrvinSkillError(IrvinBaseError): ...          # retryable=True
class IrvinSwarmError(IrvinBaseError): ...          # retryable=False

# GitHub Integration
class IrvinGitHubError(IrvinBaseError): ...        # retryable=True
class IrvinGitHubAccessError(IrvinGitHubError): ... # retryable=True
class IrvinGitHubAuthError(IrvinGitHubError): ...  # retryable=True
class IrvinGitHubRateLimitError(IrvinGitHubError): ... # retryable=True

# Configuration & State
class IrvinConfigError(IrvinBaseError): ...        # retryable=False
class IrvinValidationError(IrvinBaseError): ...    # retryable=False
class IrvinLicenseError(IrvinBaseError): ...        # retryable=False
class IrvinFeatureDisabledError(IrvinBaseError): ... # retryable=False
class IrvinNotInitializedError(IrvinBaseError): ... # retryable=False
class IrvinInternalError(IrvinBaseError): ...       # retryable=False

# Workflow-specific errors
class AgentBuildError(Exception): ...
class SwarmRuntimeError(Exception): ...
class LoopRuntimeError(Exception): ...

# Utilities
def map_error(error: Exception, context: str = "operation") -> IrvinBaseError: ...
```

## Production Checklist

Before shipping your agent orchestration to production, verify your error handling:

* [ ] You catch `IrvinBaseError` instead of bare `Exception` in your main execution loops.
* [ ] You inspect `e.is_retryable` in your retry wrappers to avoid infinite loops on validation bugs.
* [ ] You log `e.category` to your telemetry system for dashboard grouping.
* [ ] You handle `IrvinRateLimitError` and `IrvinGitHubRateLimitError` with exponential backoff.
* [ ] You catch `IrvinGuardianError` to alert the team when an agent tries to write unsafe code.
* [ ] You wrap third-party SDK calls (like `requests` or `boto3`) with `map_error` to keep the exception hierarchy pure.
* [ ] You treat `IrvinLicenseError` and `IrvinFeatureDisabledError` as fatal — do not retry.
* [ ] You catch `IrvinModelError` and `IrvinInferenceError` at startup to fail fast on missing ONNX models.

## What to read next

* [Session API](session.md): Learn how the context manager guarantees clean shutdowns even when exceptions fire.
* [Agents](agent.md): See how the healer subsystem automatically catches and recovers from `IrvinLspError` and `IrvinSandboxError`.
* [Loops](loops.md): Understand how autonomous loops use `is_retryable` to decide whether to self-correct or abort.
