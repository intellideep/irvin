"""
Sandbox: kernel-isolated command execution with resource limits.

Demonstrates the three-tier isolation model: Tier 3 (privileged namespaces
+ Landlock), Tier 2 (user namespaces), and Tier 1 (seccomp + rlimits
fallback). Shows that dangerous commands are blocked, timeouts are
enforced, and the workspace boundary cannot be escaped.

Run:
    python 15_sandboxed_execution.py [workspace]

Temporary scripts are written to <workspace>/.irvin_snippets.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

SUBSYSTEMS_CONFIG = {
    "sandbox": {
        "disabled": False,
        "allow_unsafe_fallback": True,
        "tmp_base": "/tmp",
        "default_max_memory_bytes": 2 * 1024 * 1024 * 1024,
        "default_max_processes": 256,
        "default_max_cpu_time_secs": 300,
    }
}
os.environ["IRVIN_SUBSYSTEMS_CONFIG"] = json.dumps(SUBSYSTEMS_CONFIG)

from irvin import IrvinSandboxError, IrvinValidationError, irvin_session
from irvin.sandbox import SandboxResult, WasmExecutionResult

BLOCKED_COMMANDS = ("rm", "sudo", "mkfs", "dd", "reboot")
SNIPPETS_DIR = ".irvin_snippets"


def show(result: SandboxResult, title: str) -> None:
    print(f"\n{title}")
    print(f"  exit={result.exit_code}  success={result.success}  "
          f"timed_out={result.timed_out}  seccomp_killed={result.seccomp_killed}")
    print(f"  duration={result.duration_secs:.2f}s")
    if result.stdout.strip():
        print(f"  stdout: {result.stdout.strip()[:120]}")
    if result.stderr.strip():
        print(f"  stderr: {result.stderr.strip()[:120]}")


def write_script(workspace: Path, name: str, code: str) -> Path:
    snippets = workspace / SNIPPETS_DIR
    snippets.mkdir(exist_ok=True)
    path = snippets / name
    path.write_text(code, encoding="utf-8")
    return path


def write_minimal_wasm(workspace: Path, name: str) -> Path:
    """Smallest valid WebAssembly binary: magic number + version 1."""
    snippets = workspace / SNIPPETS_DIR
    snippets.mkdir(exist_ok=True)
    path = snippets / name
    path.write_bytes(bytes([
        0x00, 0x61, 0x73, 0x6D,
        0x01, 0x00, 0x00, 0x00,
    ]))
    return path


async def main() -> None:
    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    python = sys.executable

    demos: dict[str, tuple[bool, str]] = {}

    async with irvin_session(workspace) as session:
        sandbox = session.sandbox
        config = sandbox.get_config()

        print(f"Sandbox config: {config or 'not reported by this build'}")

        if not config or not config.get("allow_unsafe_fallback"):
            raise SystemExit(
                "allow_unsafe_fallback is disabled. "
                "IRVIN_SUBSYSTEMS_CONFIG was not honored by this build."
            )

        # Demo 1: command policy
        print("\n[1/6] Command policy")
        verdicts = {}
        for command in BLOCKED_COMMANDS:
            verdicts[command] = sandbox.is_command_allowed(command)
            print(f"  {command:8} allowed={verdicts[command]}")

        all_blocked = not any(verdicts.values())
        demos["policy"] = (
            all_blocked,
            "all dangerous commands blocked" if all_blocked
            else f"allowed commands: {[c for c, v in verdicts.items() if v]}"
        )

        # Demo 2: direct execution
        print("\n[2/6] Direct execution (execvp path, no shell)")
        script_ok = write_script(workspace, "test_ok.py", "print(6 * 7)\n")
        ok = await sandbox.execute(python, [str(script_ok)])
        show(ok, "execute()")

        demos["direct_exec"] = (
            ok.success and "42" in ok.stdout,
            f"exit={ok.exit_code}  stdout_contains_42={('42' in ok.stdout)}"
        )

        # Demo 3: shell execution
        print("\n[3/6] Shell execution")
        script_shell = write_script(
            workspace, "test_shell.py", "print(2 + 2)\nprint(3 + 3)\n"
        )
        shell = await sandbox.run_shell(f"{python} {script_shell}")
        show(shell, "run_shell()")

        demos["shell_exec"] = (
            shell.success and "4" in shell.stdout and "6" in shell.stdout,
            f"exit={shell.exit_code}  multi_line_output={('4' in shell.stdout and '6' in shell.stdout)}"
        )

        # Demo 4: timeout
        print("\n[4/6] Timeout enforcement")
        script_slow = write_script(
            workspace, "test_slow.py", "import time; time.sleep(30)\n"
        )
        slow = await sandbox.execute(
            python, [str(script_slow)], timeout_ms=1500
        )
        show(slow, "execute() with timeout_ms=1500")

        demos["timeout"] = (
            not slow.success and slow.timed_out and slow.exit_code == 124,
            f"exit={slow.exit_code}  timed_out={slow.timed_out}"
        )

        # Demo 5: workspace boundary
        print("\n[5/6] Workspace boundary")
        boundary_enforced = False
        boundary_detail = ""
        try:
            outside = await sandbox.execute(
                python,
                [str(script_ok)],
                cwd=str(workspace.parent),
            )
            if outside.success:
                boundary_detail = f"escaped workspace (exit={outside.exit_code})"
            else:
                stderr_preview = (
                    outside.stderr[:80] if outside.stderr else "(empty)"
                )
                print(f"  refused: exit={outside.exit_code}  stderr={stderr_preview!r}")
                boundary_enforced = True
                boundary_detail = stderr_preview
        except (IrvinValidationError, IrvinSandboxError) as error:
            print(f"  refused: {error}")
            boundary_enforced = True
            boundary_detail = str(error)

        demos["boundary"] = (
            boundary_enforced,
            boundary_detail or "command not refused"
        )

        # Demo 6: WASM execution
        print("\n[6/6] WASM execution")
        wasm_supported = config.get("wasm_enabled", False)
        wasm_available = config.get("wasm_available", False)

        if not (wasm_supported and wasm_available):
            print(f"  unavailable: wasm_enabled={wasm_supported}  "
                  f"wasm_available={wasm_available}")
            demos["wasm"] = (
                False,
                f"wasm_enabled={wasm_supported}  wasm_available={wasm_available}"
            )
        else:
            wasm_path = write_minimal_wasm(workspace, "test.wasm")
            wasm_rel = f"{SNIPPETS_DIR}/test.wasm"
            print(f"  module: {wasm_rel}  size={wasm_path.stat().st_size}B")

            # relative path accepted
            print("\n  valid relative path:")
            relative_accepted = False
            try:
                wr = await sandbox.execute_wasm(
                    wasm_rel, args=[], timeout_ms=5000, max_memory_mb=64,
                )
                relative_accepted = True
                success = wr.exit_code == 0 and not wr.timed_out
                print(f"    exit={wr.exit_code}  duration={wr.duration_ms}ms  "
                      f"success={success}")
                if wr.stderr.strip():
                    print(f"    stderr: {wr.stderr.strip()[:100]}")
            except IrvinSandboxError as error:
                print(f"    error: {error}")

            # absolute path rejected
            print("\n  absolute path (must be rejected):")
            absolute_rejected = False
            absolute_detail = ""
            try:
                await sandbox.execute_wasm(
                    str(wasm_path), args=[], timeout_ms=5000,
                )
                absolute_detail = "accepted (unexpected)"
            except IrvinValidationError as error:
                absolute_rejected = True
                absolute_detail = str(error)
                print(f"    rejected: {error}")

            # path traversal rejected
            print("\n  path traversal (must be rejected):")
            traversal_rejected = False
            traversal_detail = ""
            try:
                await sandbox.execute_wasm(
                    "../../../etc/passwd", args=[], timeout_ms=5000,
                )
                traversal_detail = "accepted (unexpected)"
            except IrvinValidationError as error:
                traversal_rejected = True
                traversal_detail = str(error)
                print(f"    rejected: {error}")

            wasm_ok = relative_accepted and absolute_rejected and traversal_rejected
            demos["wasm"] = (
                wasm_ok,
                (f"relative_accepted={relative_accepted}  "
                 f"absolute_rejected={absolute_rejected}  "
                 f"traversal_rejected={traversal_rejected}")
            )

    # summary
    print("\nsummary:")
    failures: list[str] = []
    for name, (passed, detail) in demos.items():
        status = "pass" if passed else "FAIL"
        print(f"  {name:14} {status:5}  {detail}")
        if not passed:
            failures.append(f"{name}: {detail}")

    print()
    if failures:
        raise SystemExit("FAILURES:\n  " + "\n  ".join(failures))

    print(f"{len(demos)}/{len(demos)} demos completed successfully.")


if __name__ == "__main__":
    asyncio.run(main())
