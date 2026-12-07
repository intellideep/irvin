"""Sandbox API for secure command execution with kernel-level isolation.

This module provides a high-level Python interface to the Irvin sandbox
subsystem, which executes commands in an isolated environment using Linux
kernel namespaces, seccomp BPF filters, Landlock filesystem restrictions,
and resource limits. The sandbox prevents unauthorized filesystem access,
network connections, and dangerous syscalls while allowing legitimate
build and test operations.

Three security tiers are available depending on kernel capabilities:
Tier 3 (privileged) uses PID, mount, and network namespaces with pivot_root.
Tier 2 (unprivileged) uses user namespaces with Landlock.
Tier 1 (fallback) uses only seccomp and rlimits when namespaces are unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from .exceptions import IrvinFeatureDisabledError, IrvinValidationError

if TYPE_CHECKING:
    from .irvin_core import SandboxOutput, SandboxTools, WasmExecutionOutput


@dataclass
class SandboxResult:
    """Result from a sandboxed command execution.

    Contains the process exit code, captured stdout and stderr, execution
    duration, and flags indicating whether the process was terminated by
    timeout or seccomp filter violation.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False
    seccomp_killed: bool = False

    @classmethod
    def from_ffi(cls, output: SandboxOutput) -> SandboxResult:
        """Construct SandboxResult from the FFI SandboxOutput object."""
        return cls(
            exit_code=output.exit_code,
            stdout=output.stdout,
            stderr=output.stderr,
            duration_ms=output.duration_ms,
            timed_out=output.timed_out,
            seccomp_killed=output.seccomp_killed,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
            "seccomp_killed": self.seccomp_killed,
            "success": self.success,
        }

    @property
    def success(self) -> bool:
        """Check if the command completed successfully.

        Returns True only when the exit code is zero and the process was
        neither timed out nor killed by the seccomp filter.
        """
        return (
            self.exit_code == 0
            and not self.timed_out
            and not self.seccomp_killed
        )

    @property
    def is_clean_exit(self) -> bool:
        """Check if the process exited cleanly with code zero.

        Unlike success, this does not consider timeout or seccomp status.
        Useful when you need to distinguish between a clean zero exit and
        an abnormal termination that happened to produce exit code zero.
        """
        return self.exit_code == 0

    @property
    def has_output(self) -> bool:
        """Check if the command produced any stdout content."""
        return len(self.stdout.strip()) > 0

    @property
    def has_errors(self) -> bool:
        """Check if the command produced any stderr content."""
        return len(self.stderr.strip()) > 0

    @property
    def total_output_bytes(self) -> int:
        """Total bytes of stdout and stderr combined."""
        return len(self.stdout) + len(self.stderr)

    @property
    def duration_secs(self) -> float:
        """Execution duration in seconds."""
        return self.duration_ms / 1000.0

    def __repr__(self) -> str:
        status = "ok" if self.success else f"exit={self.exit_code}"
        if self.timed_out:
            status = "timeout"
        elif self.seccomp_killed:
            status = "seccomp_killed"
        return (
            f"SandboxResult({status}, "
            f"{self.duration_ms}ms, "
            f"{self.total_output_bytes} bytes)"
        )


@dataclass
class WasmExecutionResult:
    """Result from a sandboxed WebAssembly module execution.

    Contains the module exit code, captured WASI stdout and stderr,
    execution duration, and a flag indicating whether the module was
    terminated by timeout. Unlike :class:`SandboxResult`, there is no
    ``seccomp_killed`` flag because WASM modules cannot invoke native
    syscalls directly.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False

    @classmethod
    def from_ffi(cls, output: WasmExecutionOutput) -> WasmExecutionResult:
        """Construct WasmExecutionResult from the FFI WasmExecutionOutput object."""
        return cls(
            exit_code=output.exit_code,
            stdout=output.stdout,
            stderr=output.stderr,
            duration_ms=output.duration_ms,
            timed_out=output.timed_out,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
            "success": self.success,
        }

    @property
    def success(self) -> bool:
        """Check if the module completed successfully.

        Returns True only when the exit code is zero and the module was
        not terminated by the execution timeout.
        """
        return self.exit_code == 0 and not self.timed_out

    @property
    def is_clean_exit(self) -> bool:
        """Check if the module exited cleanly with code zero."""
        return self.exit_code == 0

    @property
    def has_output(self) -> bool:
        """Check if the module produced any WASI stdout content."""
        return len(self.stdout.strip()) > 0

    @property
    def has_errors(self) -> bool:
        """Check if the module produced any WASI stderr content."""
        return len(self.stderr.strip()) > 0

    @property
    def total_output_bytes(self) -> int:
        """Total bytes of stdout and stderr combined."""
        return len(self.stdout) + len(self.stderr)

    @property
    def duration_secs(self) -> float:
        """Execution duration in seconds."""
        return self.duration_ms / 1000.0

    def __repr__(self) -> str:
        if self.success:
            status = "ok"
        elif self.timed_out:
            status = "timeout"
        else:
            status = f"exit={self.exit_code}"
        return (
            f"WasmExecutionResult({status}, "
            f"{self.duration_ms}ms, "
            f"{self.total_output_bytes} bytes)"
        )


class SandboxAPI:
    """High-level API for secure sandboxed command execution.

    The sandbox subsystem executes commands in an isolated environment
    with multiple layers of security: filesystem restrictions via Landlock
    or bind mounts, syscall filtering via seccomp BPF, resource limits
    via rlimits, and optional network isolation via network namespaces.

    Commands that attempt blocked syscalls (mount, pivot_root, ptrace,
    reboot, etc.) are terminated immediately by the seccomp filter.
    Commands that exceed resource limits (memory, CPU time, process count)
    are killed by the kernel.

    The sandbox can be disabled entirely via the IRVIN_SANDBOX_DISABLED
    environment variable or the sandbox_disabled flag in the workspace
    configuration. When disabled, commands run without isolation but
    the same API is preserved.

    In addition to the Linux sandbox, this class exposes a portable
    WebAssembly sandbox powered by Wasmtime. WASM modules can be compiled
    and executed on any platform where the ``wasm-sandbox`` feature was
    compiled in, independent of Linux namespaces and seccomp.

    Use `.to_dict()` on any returned object if you need the raw dictionary form.
    """

    __slots__ = ("_sandbox",)

    def __init__(self, sandbox_tools: SandboxTools) -> None:
        """Initialize SandboxAPI with engine tools reference.

        The sandbox_tools parameter provides access to the underlying Rust
        sandbox implementation through the FFI boundary.
        """
        self._sandbox = sandbox_tools

    async def execute(
        self,
        command: str,
        args: list[str],
        cwd: Optional[str] = None,
        timeout_ms: Optional[int] = None,
    ) -> SandboxResult:
        """Execute a command with arguments in the sandbox.

        Runs the specified command with the given arguments inside the
        sandboxed environment. The command is validated against the
        blocked commands list before execution. Arguments are passed
        directly without shell interpretation, preventing injection
        attacks.

        The cwd parameter specifies the working directory for the command.
        It must be within the workspace boundary or None to use the
        workspace root. The timeout_ms parameter sets the maximum
        execution time in milliseconds, defaulting to 30000 (30 seconds)
        when not specified.

        Returns a SandboxResult containing exit_code, stdout, stderr,
        duration_ms, timed_out, seccomp_killed, and a computed success
        property. Use .to_dict() if you need the raw dictionary form.

        Raises IrvinValidationError if command is empty or timeout_ms is
        invalid.
        """
        if not command or not command.strip():
            raise IrvinValidationError("command cannot be empty")

        if args is None:
            raise IrvinValidationError("args cannot be None")

        if cwd is not None and not cwd.strip():
            raise IrvinValidationError("cwd cannot be empty when provided")

        if timeout_ms is not None and timeout_ms <= 0:
            raise IrvinValidationError("timeout_ms must be positive")

        result = await self._sandbox.execute(command, args, cwd, timeout_ms)
        return SandboxResult.from_ffi(result)

    async def run_shell(
        self,
        shell_command: str,
        cwd: Optional[str] = None,
        timeout_ms: Optional[int] = None,
    ) -> SandboxResult:
        """Execute a shell command string in the sandbox.

        Runs the specified command through the system shell (sh -c on
        Unix, cmd /C on Windows) inside the sandboxed environment.
        Unlike execute(), this method accepts a full command string that
        is interpreted by the shell, supporting pipes, redirects, and
        other shell features.

        The shell_command parameter is validated against the blocked
        commands list before execution. Dangerous commands like rm, sudo,
        reboot, and mkfs are rejected regardless of the shell context.

        The cwd parameter specifies the working directory for the command.
        It must be within the workspace boundary or None to use the
        workspace root. The timeout_ms parameter sets the maximum
        execution time in milliseconds, defaulting to 30000 (30 seconds).

        Returns a SandboxResult containing exit_code, stdout, stderr,
        duration_ms, timed_out, seccomp_killed, and a computed success
        property. Use .to_dict() if you need the raw dictionary form.

        Raises IrvinValidationError if shell_command is empty or
        timeout_ms is invalid.
        """
        if not shell_command or not shell_command.strip():
            raise IrvinValidationError("shell_command cannot be empty")

        if cwd is not None and not cwd.strip():
            raise IrvinValidationError("cwd cannot be empty when provided")

        if timeout_ms is not None and timeout_ms <= 0:
            raise IrvinValidationError("timeout_ms must be positive")

        result = await self._sandbox.run_shell(shell_command, cwd, timeout_ms)
        return SandboxResult.from_ffi(result)

    async def execute_wasm(
        self,
        wasm_module_path: str,
        args: Optional[list[str]] = None,
        timeout_ms: Optional[int] = None,
        max_memory_mb: Optional[int] = None,
    ) -> WasmExecutionResult:
        """Execute a compiled WebAssembly module inside the WASM sandbox.

        Runs the ``.wasm`` module located at ``wasm_module_path`` (relative
        to the workspace root) inside an isolated Wasmtime instance with
        WASI preview 1 support. The workspace directory is mounted
        read-only at ``/workspace`` and a temporary directory is mounted
        read-write at ``/tmp``.

        The ``args`` parameter is forwarded to the module as the WASI
        command-line arguments (``argv``). The first element of ``argv``
        inside the module is always ``"wasm-sandbox"``.

        ``timeout_ms`` controls the wall-clock execution limit and
        defaults to 60 seconds. ``max_memory_mb`` caps the WASM linear
        memory; values above the engine's configured maximum are silently
        clamped.

        Returns a WasmExecutionResult dataclass containing ``exit_code``,
        ``stdout``, ``stderr``, ``duration_ms``, ``timed_out`` and a
        computed ``success`` property. Use .to_dict() if you need the
        raw dictionary form.

        Raises:
            IrvinValidationError: if the module path is empty, not
                relative, does not have a ``.wasm`` extension, or if any
                numeric parameter is invalid.
            IrvinFeatureDisabledError: if the SDK was built without the
                ``wasm-sandbox`` feature.
        """
        if not wasm_module_path or not wasm_module_path.strip():
            raise IrvinValidationError("wasm_module_path cannot be empty")

        if wasm_module_path.strip().startswith("/"):
            raise IrvinValidationError(
                "wasm_module_path must be relative to the workspace root"
            )

        if ".." in wasm_module_path.split("/"):
            raise IrvinValidationError(
                "wasm_module_path must not contain '..' components"
            )

        if not wasm_module_path.lower().endswith(".wasm"):
            raise IrvinValidationError(
                "wasm_module_path must have a .wasm extension"
            )

        if args is not None and not isinstance(args, list):
            raise IrvinValidationError("args must be a list of strings or None")

        if timeout_ms is not None and timeout_ms <= 0:
            raise IrvinValidationError("timeout_ms must be positive")

        if max_memory_mb is not None and max_memory_mb <= 0:
            raise IrvinValidationError("max_memory_mb must be positive")

        effective_args = args if args is not None else []
        result = await self._sandbox.execute_wasm(
            wasm_module_path, effective_args, timeout_ms, max_memory_mb
        )
        return WasmExecutionResult.from_ffi(result)

    def compile_wasm(self, wasm_module_path: str) -> bool:
        """Validate and compile a WASM module without executing it.

        Useful in CI pipelines to verify module integrity before
        deployment. The module is loaded by the Wasmtime engine and its
        WebAssembly bytecode is validated.

        Returns ``True`` when the module compiles successfully.

        Raises:
            IrvinValidationError: if the module path is empty, not
                relative, or does not have a ``.wasm`` extension.
            IrvinFeatureDisabledError: if the SDK was built without the
                ``wasm-sandbox`` feature.
            RuntimeError: if the module is malformed or fails
                compilation.
        """
        if not wasm_module_path or not wasm_module_path.strip():
            raise IrvinValidationError("wasm_module_path cannot be empty")

        if wasm_module_path.strip().startswith("/"):
            raise IrvinValidationError(
                "wasm_module_path must be relative to the workspace root"
            )

        if ".." in wasm_module_path.split("/"):
            raise IrvinValidationError(
                "wasm_module_path must not contain '..' components"
            )

        if not wasm_module_path.lower().endswith(".wasm"):
            raise IrvinValidationError(
                "wasm_module_path must have a .wasm extension"
            )

        return bool(self._sandbox.compile_wasm(wasm_module_path))

    def is_command_allowed(self, command: str) -> bool:
        """Check if a command is allowed by sandbox security policies.

        Validates the command against the blocked commands list which
        includes dangerous operations like rm, mkfs, dd, sudo, reboot,
        shutdown, and other system-altering commands. The check is
        performed on the base command name, stripping any path prefix.

        Returns True if the command is allowed, False if it is blocked
        by the sandbox policy. Raises IrvinValidationError if command
        is empty.
        """
        if not command or not command.strip():
            raise IrvinValidationError("command cannot be empty")

        return self._sandbox.is_command_allowed(command)

    def is_disabled(self) -> bool:
        """Check if the sandbox subsystem is currently disabled.

        Returns True if sandboxing has been disabled via environment
        variable or workspace configuration. When disabled, commands
        execute without isolation but the same API is preserved.

        This is useful for diagnostic output and for deciding whether
        to warn users about reduced security posture.
        """
        if hasattr(self._sandbox, "is_sandbox_disabled"):
            return bool(self._sandbox.is_sandbox_disabled())
        return False

    def has_wasm_support(self) -> bool:
        """Check whether the WASM sandbox engine is available.

        Returns ``True`` when the SDK was compiled with the
        ``wasm-sandbox`` feature, meaning :meth:`execute_wasm` and
        :meth:`compile_wasm` are operational. Returns ``False`` when
        only the Linux sandbox is available.
        """
        if hasattr(self._sandbox, "has_wasm_support"):
            return bool(self._sandbox.has_wasm_support())
        return False

    def get_config(self) -> dict[str, Any]:
        """Get the current sandbox configuration.

        Returns a dictionary containing the sandbox configuration for
        both the Linux and the WASM engines. The Linux section includes
        whether seccomp and Landlock are enabled, network isolation
        status, memory and process limits, CPU time limits, and
        workspace-only enforcement settings. The WASM section adds
        ``wasm_enabled`` (compiled-in) and ``wasm_available`` (runtime
        check via Wasmtime) flags.
        """
        if hasattr(self._sandbox, "get_config"):
            return self._sandbox.get_config()
        return {}
