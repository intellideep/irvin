# Troubleshooting

This page covers the most common issues encountered when installing, configuring, and running the Irvin SDK.

## Installation Issues

### `ImportError: The Irvin Rust extension could not be loaded`

The native binary module failed to import. This usually means the package was installed without compiling the Rust extension.

**Fix:**

```bash
maturin develop --release
```

Verify with:

```python
from irvin import require_rust
require_rust()  # raises ImportError with details if broken
```

### `ModuleNotFoundError: No module named 'irvin'`

The SDK is not installed in the current Python environment.

**Fix:**

```bash
pip install -e .
```

## Engine Startup Issues

### `IrvinConfigError: Models directory not found`

The engine cannot locate the ONNX models folder. This happens on first run or when `.irvin/models` was deleted.

**Fix:**

```bash
irvin init
# or manually create the directory
mkdir -p .irvin/models
```

The engine downloads the required models automatically on the next startup.

### `ValueError: session_budget_usd must be a positive amount`

You passed a zero or negative budget cap.

**Fix:** Pass a positive float, or omit the argument entirely.

```python
# Correct
async with irvin_session(budget_usd=5.00) as session:
    ...

# Raises ValueError
async with irvin_session(budget_usd=0) as session:
    ...
```

### `ValueError: IRVIN_SUBSYSTEMS_CONFIG contains invalid JSON`

The environment variable holds malformed JSON.

**Fix:** Validate the string:

```bash
echo "$IRVIN_SUBSYSTEMS_CONFIG" | python -m json.tool
```

## Workspace Discovery

### Engine uses the wrong workspace directory

When no `.irvin.json` exists in any parent directory, the engine falls back to the current working directory. Running Python from `/tmp` or your home folder will index the wrong location.

**Fix:** Pin the workspace explicitly:

```bash
export IRVIN_WORKSPACE_PATH=/path/to/project
```

```python
async with irvin_session(workspace="/path/to/project") as session:
    ...
```

## LSP and Code Intelligence

### `IrvinLspError: Language server unavailable`

The workspace lacks a language server for the target file extension.

**Fix:** Install the required LSP binary:

| Language | Server |
| :--- | :--- |
| Python | `pip install pyright` |
| Rust | `rustup component add rust-analyzer` |
| TypeScript | `npm install -g typescript-language-server` |

Then verify:

```bash
irvin doctor
```

### `find_definition` returns `None`

The symbol genuinely does not exist in the indexed codebase.

**Fix:**
- Verify the symbol name spelling.
- Ensure the target file is within the workspace boundary.
- Run `irvin search <symbol>` to confirm the symbol is indexed.

## Memory and Search

### `IrvinInternalError: Search index unavailable`

The embedder or code graph failed to initialize.

**Fix:**

```python
async with irvin_session() as session:
    health = await session.health()
    print(health)
```

Check that ONNX models are downloaded and `irvin doctor` passes.

### `IrvinValidationError: content cannot be empty`

You passed an empty string to `memory.index()` or `engram.store()`.

**Fix:** Provide meaningful text content.

## License Issues

### `IrvinLicenseError: hardware mismatch`

The license key is bound to a different machine's fingerprint.

**Fix:**

1. Deactivate on the original machine: `irvin license deactivate`
2. Reactivate with the same key on the new machine: `irvin license activate <key>`

### `IrvinFeatureDisabledError` when calling Swarm or Skills

You are running on a Free tier license.

**Fix:**

```python
if session.license.has_feature("swarm"):
    await session.swarm.orchestrate(...)
else:
    print("Upgrade to Pro to enable swarms")
```

## GitHub Integration

### `IrvinGitHubAuthError: Missing or invalid App credentials`

Credentials are missing from the OS keychain.

**Fix:**

```bash
irvin github login
```

### `IrvinGitHubRateLimitError`

You exceeded GitHub's API rate limits.

**Fix:** Implement exponential backoff in autonomous loops:

```python
from irvin.exceptions import IrvinGitHubRateLimitError
import asyncio

try:
    await session.github.create_pr(...)
except IrvinGitHubRateLimitError:
    await asyncio.sleep(60)
    # retry
```

## Sandbox and Security

### Sandbox silently returns `seccomp_killed=True`

The command attempted a blocked syscall (e.g., `mount`, `ptrace`).

**Fix:** Rewrite the command to avoid restricted kernel operations. Check allowed commands:

```python
if session.sandbox.is_command_allowed("sudo"):
    # allowed
else:
    print("blocked")
```

### `IrvinSandboxError` in Docker without `--privileged`

The kernel cannot create namespaces.

**Fix:**

```json
{
  "sandbox_disabled": true
}
```

Add this to `.irvin.json` or pass `sandbox_disabled=True` to `create_engine()`.

## Network and Rate Limits

### `IrvinRateLimitError` during LLM calls

You hit the provider's RPM or TPM cap.

**Fix:** Use exponential backoff:

```python
from irvin.exceptions import IrvinBaseError

async def run_with_retry(coro, max_attempts=3):
    for attempt in range(1, max_attempts + 1):
        try:
            return await coro
        except IrvinBaseError as e:
            if not e.is_retryable or attempt == max_attempts:
                raise
            await asyncio.sleep(2 ** attempt)
```

### `IrvinNetworkError: DNS failure` or socket timeout

Network connectivity issue.

**Fix:** Check your proxy configuration:

```bash
export IRVIN_PROXY_URL=http://corp-proxy:8080
```

## Getting More Help

- Run `irvin doctor` to diagnose workspace and engine health.
- Check engine status: session.health()`
- Inspect telemetry: `session.telemetry.get_health()`
- Open an issue: [GitHub Issues](https://github.com/intellideep/irvin/issues)

## What to read next

* [Agent API](agent.md): See how these dataclasses are used to construct agent specifications and parse execution reports.
* [Session API](session.md): Understand how the context manager yields infrastructure tools that return these exact typed objects.
* [Exceptions](exceptions.md): Learn how the engine maps generic Python errors into the strict Irvin exception hierarchy.
