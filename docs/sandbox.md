# Sandbox

The Sandbox executes code in strict isolation. It provides two engines: a Linux kernel-level sandbox using namespaces, seccomp BPF, and Landlock for shell commands, and a cross-platform WebAssembly (WASM) sandbox powered by Wasmtime for `.wasm` modules. 

You use it to run untrusted code, test suites, build scripts, and portable WASM plugins safely without risking the host machine.

## Quickstart

Before you start:
* [ ] Workspace initialized with `irvin init`
* [ ] Sandbox enabled in `.irvin.json` (`"sandbox_disabled": false`)
* [ ] SDK compiled with the `wasm-sandbox` feature (if you plan to run WASM modules)

### 1. Run a safe command

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # Returns a SandboxResult dataclass directly
        result = await session.sandbox.execute(
            command="pytest",
            args=["tests/", "-q"],
            timeout_ms=15000
        )
        
        print(f"Exit code: {result.exit_code}")
        print(f"Success: {result.success}")
        print(result.stdout)

asyncio.run(main())
```

Arguments are passed directly to the executable. The shell never interprets them, preventing injection attacks.

### 2. Run a shell pipeline

```python
async with irvin_session() as session:
    result = await session.sandbox.run_shell(
        shell_command="cat requirements.txt | grep fastapi",
        timeout_ms=5000
    )
    
    if result.has_output:
        print(result.stdout)
```

### 3. Check for abnormal termination

```python
if result.timed_out:
    print("The command took too long.")
elif result.seccomp_killed:
    print("The command tried a blocked syscall.")
elif result.success:
    print("Clean execution.")
```

### 4. Execute a WebAssembly module

```python
async with irvin_session() as session:
    # Synchronous check - no await needed
    if session.sandbox.has_wasm_support():
        wasm_result = await session.sandbox.execute_wasm(
            wasm_module_path="plugins/filter.wasm",
            args=["--input", "data.json"],
            timeout_ms=10000,
            max_memory_mb=128
        )
        print(f"WASM exit code: {wasm_result.exit_code}")
        print(f"WASM success: {wasm_result.success}")
        print(wasm_result.stdout)
```

## Executing Commands (Linux Sandbox)

You have two ways to run native code on Linux. Use `execute` for standard binaries. Use `run_shell` when you need pipes, redirects, or environment variable expansion. Both methods return fully typed `SandboxResult` dataclasses directly.

### Safe execution

```python
result = await session.sandbox.execute(
    command="cargo",
    args=["test", "--release"],
    cwd="src/backend",
    timeout_ms=60000
)
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `command` | `str` | Yes | — | Base command to execute (e.g., `"cargo"`, `"pytest"`). Must be non-empty. |
| `args` | `list[str]` | Yes | — | Arguments passed directly. Never shell-quoted. Must not be `None`. |
| `cwd` | `str` or `None` | No | `None` | Working directory relative to workspace root. Must be non-empty when provided. |
| `timeout_ms` | `int` or `None` | No | `30000` | Maximum wall-clock time in milliseconds. Must be positive when provided. |

### Shell execution

```python
result = await session.sandbox.run_shell(
    shell_command="npm run build > build.log 2>&1",
    cwd="frontend",
    timeout_ms=120000
)
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `shell_command` | `str` | Yes | — | Full shell string passed to `/bin/sh -c` (Unix) or `cmd /C` (Windows). Must be non-empty. |
| `cwd` | `str` or `None` | No | `None` | Working directory relative to workspace root. |
| `timeout_ms` | `int` or `None` | No | `30000` | Maximum wall-clock time in milliseconds. Must be positive when provided. |

> 🟡 **Warning:** `run_shell` interprets the string through the system shell. Never pass unsanitized user input into `shell_command` to avoid shell injection vulnerabilities.

## Executing WebAssembly Modules (WASM Sandbox)

Use the WASM engine to run compiled `.wasm` binaries. This engine is fully cross-platform (Linux, macOS, Windows) and isolates the process inside a Wasmtime instance with WASI preview 1 support.

```python
result = await session.sandbox.execute_wasm(
    wasm_module_path="agents/analyzer.wasm",
    args=["--payload", "event.json"],
    timeout_ms=30000,
    max_memory_mb=256
)
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `wasm_module_path` | `str` | Yes | — | Path to the `.wasm` file relative to the workspace root. Must end in `.wasm`, must not start with `/`, and must not contain `..` components. |
| `args` | `list[str]` or `None` | No | `[]` | Command-line arguments passed to the module via WASI `argv`. The first element inside the module is always `"wasm-sandbox"`. |
| `timeout_ms` | `int` or `None` | No | `60000` | Maximum wall-clock time in milliseconds. Must be positive when provided. |
| `max_memory_mb` | `int` or `None` | No | Engine config | Maximum linear memory in megabytes. Values above the engine's configured maximum are silently clamped. Must be positive when provided. |

> 🟢 **Tip:** The workspace directory is mounted read-only at `/workspace` inside the WASM environment, and a temporary directory is mounted read-write at `/tmp`. This ensures WASM modules cannot modify your source code.

### Validation rules

The WASM methods enforce strict path validation:

- **Empty paths** are rejected with `IrvinValidationError`.
- **Absolute paths** (starting with `/`) are rejected.
- **Path traversal** (`..` components) is rejected.
- **Non-WASM extensions** are rejected — the path must end with `.wasm`.

## Result Objects

Every execution returns a typed dataclass. It tells you exactly how the process terminated and what it produced.

### SandboxResult (Linux)

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `exit_code` | `int` | Process exit code. Zero usually means success. |
| `stdout` | `str` | Captured standard output. |
| `stderr` | `str` | Captured standard error. |
| `duration_ms` | `int` | Wall-clock execution time in milliseconds. |
| `timed_out` | `bool` | `True` if the process exceeded `timeout_ms`. |
| `seccomp_killed` | `bool` | `True` if the kernel killed the process for a blocked syscall. |

### SandboxResult computed properties

| Property | Returns | Purpose |
| :--- | :--- | :--- |
| `success` | `bool` | `True` only when exit code is zero, not timed out, and not seccomp killed. |
| `is_clean_exit` | `bool` | `True` if exit code is exactly zero, ignoring timeout/seccomp status. |
| `has_output` | `bool` | `True` if `stdout` contains non-whitespace characters. |
| `has_errors` | `bool` | `True` if `stderr` contains non-whitespace characters. |
| `total_output_bytes` | `int` | Combined byte length of `stdout` and `stderr`. |
| `duration_secs` | `float` | Execution duration in seconds. |

Use `.to_dict()` on any result if you need the raw dictionary form. The dictionary includes all fields plus the computed `success` property.

### WasmExecutionResult (WebAssembly)

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `exit_code` | `int` | WASM exit code. Zero means success, non-zero indicates a trap or host error. |
| `stdout` | `str` | Captured WASI standard output. |
| `stderr` | `str` | Captured WASI standard error. |
| `duration_ms` | `int` | Wall-clock execution time in milliseconds. |
| `timed_out` | `bool` | `True` if the module exceeded `timeout_ms`. |

### WasmExecutionResult computed properties

| Property | Returns | Purpose |
| :--- | :--- | :--- |
| `success` | `bool` | `True` only when exit code is zero and not timed out. |
| `is_clean_exit` | `bool` | `True` if exit code is exactly zero. |
| `has_output` | `bool` | `True` if `stdout` contains non-whitespace characters. |
| `has_errors` | `bool` | `True` if `stderr` contains non-whitespace characters. |
| `total_output_bytes` | `int` | Combined byte length of `stdout` and `stderr`. |
| `duration_secs` | `float` | Execution duration in seconds. |

> ℹ️ **Note:** `WasmExecutionResult` does not include `seccomp_killed` because WebAssembly modules cannot invoke native syscalls directly. The WASM engine provides isolation at the bytecode level.

## Execution Engines & Security Tiers

The sandbox adapts to your host environment automatically.

### Linux Sandbox Tiers

| Tier | Environment | Isolation Mechanisms |
| :--- | :--- | :--- |
| **Tier 3** | Privileged (Root) | PID, mount, and network namespaces with `pivot_root`. |
| **Tier 2** | Unprivileged | User namespaces with Landlock filesystem restrictions. |
| **Tier 1** | Fallback (Docker/CI) | Seccomp BPF and resource limits (rlimits) only. |

### WebAssembly Engine

| Engine | Environment | Isolation Mechanisms |
| :--- | :--- | :--- |
| **WASM** | Cross-platform | Wasmtime engine, WASI preview 1, linear memory caps, no native syscall access. |

You can check which engines are active and inspect the live limits.

```python
async with irvin_session() as session:
    config = session.sandbox.get_config()
    
    print(f"Linux Network disabled: {config.get('network_disabled')}")
    print(f"WASM Engine compiled: {config.get('wasm_enabled')}")
    print(f"WASM Runtime available: {config.get('wasm_available')}")
```

## Pre-flight Checks

Validate commands and modules before executing them to avoid wasting resources on blocked operations.

### Command Allowlist

Check whether a command is permitted before executing it. This method is **synchronous**.

```python
async with irvin_session() as session:
    is_allowed = session.sandbox.is_command_allowed("sudo")
    
    if not is_allowed:
        print("This command is blocked by the sandbox policy.")
    else:
        print("Command is allowed.")
```

Dangerous commands like `rm`, `mkfs`, `dd`, `sudo`, `reboot`, `shutdown`, and other system-altering commands are rejected regardless of the shell context.

### WASM Compilation & Validation

Use `compile_wasm` to verify that a module is well-formed without actually running it. This is highly recommended for CI/CD pipelines.

```python
async with irvin_session() as session:
    if session.sandbox.has_wasm_support():
        is_valid = session.sandbox.compile_wasm("plugins/analyzer.wasm")
        if is_valid:
            print("Module is valid and ready for deployment.")
```

### Sandbox Availability

Check whether the sandbox is enabled or disabled. 

```python
async with irvin_session() as session:
    if session.sandbox.is_disabled():
        print("⚠️ Sandbox is disabled. Commands run without isolation.")
    else:
        print("✅ Sandbox is active.")
```

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: command cannot be empty` | Passed an empty string to `execute`. | Provide a valid base command string. |
| `IrvinValidationError: args cannot be None` | Passed `None` as the args list to `execute`. | Pass an empty list `[]` for no arguments. |
| `IrvinValidationError: timeout_ms must be positive` | Passed zero or a negative integer. | Use a positive integer for milliseconds. |
| `IrvinValidationError: cwd cannot be empty when provided` | Passed an empty string for the working directory. | Pass `None` for the workspace root, or a valid relative path. |
| `IrvinValidationError: shell_command cannot be empty` | Passed an empty string to `run_shell`. | Provide a valid shell command string. |
| `IrvinValidationError: wasm_module_path cannot be empty` | Passed an empty string to WASM methods. | Provide a valid relative path to a `.wasm` file. |
| `IrvinValidationError: wasm_module_path must be relative` | Passed an absolute path starting with `/`. | Use paths relative to the workspace root. |
| `IrvinValidationError: wasm_module_path must not contain '..'` | Passed a path with parent directory references. | Use only workspace-relative paths without `..`. |
| `IrvinValidationError: wasm_module_path must have a .wasm extension` | Passed a non-WASM file to WASM methods. | Ensure the target file ends with `.wasm`. |
| `IrvinFeatureDisabledError` | The SDK was built without the `wasm-sandbox` feature. | Rebuild/reinstall the SDK with WASM support enabled. |
| `RuntimeError` during `compile_wasm` | The module is malformed or fails compilation. | Verify the WASM file was built correctly. |
| Process exits with `seccomp_killed=True` | The Linux command attempted a blocked syscall. | Rewrite the command to avoid restricted kernel operations. |

## Full Reference

```python
class SandboxAPI:
    # --- Linux Sandbox (async, returns typed results) ---
    async def execute(
        self, 
        command: str, 
        args: list[str], 
        cwd: str | None = None, 
        timeout_ms: int | None = None
    ) -> SandboxResult: ...
    
    async def run_shell(
        self, 
        shell_command: str, 
        cwd: str | None = None, 
        timeout_ms: int | None = None
    ) -> SandboxResult: ...
    
    # WASM Sandbox
    async def execute_wasm(
        self, 
        wasm_module_path: str, 
        args: list[str] | None = None, 
        timeout_ms: int | None = None, 
        max_memory_mb: int | None = None
    ) -> WasmExecutionResult: ...
    
    def compile_wasm(self, wasm_module_path: str) -> bool: ...  # Synchronous
    
    # Introspection
    def is_command_allowed(self, command: str) -> bool: ...
    def is_disabled(self) -> bool: ...
    def has_wasm_support(self) -> bool: ...
    def get_config(self) -> dict[str, Any]: ...

@dataclass
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False
    seccomp_killed: bool = False
    
    @property
    def success(self) -> bool: ...
    @property
    def is_clean_exit(self) -> bool: ...
    @property
    def has_output(self) -> bool: ...
    @property
    def has_errors(self) -> bool: ...
    @property
    def total_output_bytes(self) -> int: ...
    @property
    def duration_secs(self) -> float: ...
    
    def to_dict(self) -> dict[str, Any]: ...

@dataclass
class WasmExecutionResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False
    
    @property
    def success(self) -> bool: ...
    @property
    def is_clean_exit(self) -> bool: ...
    @property
    def has_output(self) -> bool: ...
    @property
    def has_errors(self) -> bool: ...
    @property
    def total_output_bytes(self) -> int: ...
    @property
    def duration_secs(self) -> float: ...
    
    def to_dict(self) -> dict[str, Any]: ...
```

## Production Checklist

Before running autonomous agent loops that execute shell commands or WASM plugins, verify these items:

* [ ] You use `execute` instead of `run_shell` whenever possible to prevent shell injection.
* [ ] You set explicit `timeout_ms` values to prevent infinite hangs in CI/CD pipelines.
* [ ] You check `result.seccomp_killed` to understand why a native build script failed silently.
* [ ] You verify `is_disabled()` and log a warning if the Linux sandbox falls back to Tier 1 or is turned off entirely.
* [ ] You never pass absolute paths or `..` components to the `cwd` or `wasm_module_path` parameters.
* [ ] You check `has_wasm_support()` before invoking WASM methods to gracefully handle environments compiled without the feature.
* [ ] You use `compile_wasm` in your deployment pipelines to verify WASM module integrity before execution.
* [ ] You pass an empty list `[]` rather than `None` for `args` when the command takes no arguments.
* [ ] You use `.to_dict()` when piping sandbox results into external logging or JSON APIs.

## What to read next

* [Agents](agent.md): See how the healer uses the sandbox to validate code patches automatically.
* [Guardian API](guardian.md): Learn how to block unsafe code patterns before they even reach the sandbox execution phase.
* [Loops](loops.md): Understand how autonomous loops use sandbox exit codes to trigger self-correction iterations.
* [Session API](session.md): Understand how the session exposes the sandbox alongside every other infrastructure tool.
