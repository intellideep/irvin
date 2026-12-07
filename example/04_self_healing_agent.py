"""
Self-healing: reproduce a failure, let the agent repair it, confirm the fix.

Writes a small module with a deliberate bug and a test that catches it, runs
the test to capture the traceback, and hands that traceback to the healer.
Every repair attempt is checked with verify_command; the loop stops when the
command exits cleanly or the attempt budget runs out. The script then runs the
test again on its own rather than trusting the report alone.

Setup:
    irvin init                 # run once inside your project
    export GEMINI_API_KEY=...  # https://aistudio.google.com/apikey

Run:
    python 04_self_healing_agent.py [workspace]   # defaults to the current directory
"""

import asyncio
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from irvin import Agent, Provider, Secret, irvin_session
from irvin.exceptions import IrvinBaseError

MODULE = '''\
def apply_discount(price: float, percent: float) -> float:
    """Return the price after a percentage discount (percent is 0-100)."""
    return price - price * percent
'''

TEST = '''\
from pricing import apply_discount

assert apply_discount(100.0, 20.0) == 80.0, "20% off 100 should be 80"
assert apply_discount(50.0, 10.0) == 45.0, "10% off 50 should be 45"
print("pricing tests passed")
'''


def run_test(test_path: Path) -> subprocess.CompletedProcess:
    """Run the test script and capture its output."""
    return subprocess.run(
        [sys.executable, str(test_path)],
        capture_output=True,
        text=True,
        cwd=str(test_path.parent),  # FIX: ensure import resolution
    )


async def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is not set; export it first.")

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    demo = workspace / "healer_demo"

    # Clean previous demo artifacts to avoid stale state between runs
    if demo.exists():
        shutil.rmtree(demo)
    demo.mkdir(parents=True, exist_ok=True)

    module_path = demo / "pricing.py"
    test_path = demo / "test_pricing.py"
    module_path.write_text(MODULE, encoding="utf-8")
    test_path.write_text(TEST, encoding="utf-8")

    # Reproduce the failure. The traceback carries the file and line number,
    # which is the context the healer starts from.
    failure = run_test(test_path)
    if failure.returncode == 0:
        raise SystemExit("The demo test passed unexpectedly; nothing to heal.")
    print(failure.stderr.strip())

    # Absolute paths keep the command independent of the healer's cwd.
    verify_command = f"{shlex.quote(sys.executable)} {shlex.quote(str(test_path))}"

    async with irvin_session(workspace) as session:
        # Index the code graph so the healer has structural context
        # about the module it needs to fix. Non-fatal if it fails.
        try:
            await session.graph.index_repository(["py"])
        except Exception:
            pass

        agent = Agent(
            session=session,
            provider=Provider.Gemini,
            api_key=Secret.env("GEMINI_API_KEY"),
            model="gemini-3.8-flash",
            role="backend",
            name="healer",
        )

        try:
            report = await agent.heal(
                error_message=(
                    f"{failure.stderr}\n"
                    f"Fix the implementation in {module_path}. "
                    "The test is correct and must not be modified."
                ),
                verify_command=verify_command,
                max_attempts=3,
                timeout_secs=180,
            )
        except IrvinBaseError as e:
            print(f"Healer failed: {e.category} — {e}")
            if e.is_retryable:
                print("Error was transient; a retry might succeed.")
            raise SystemExit(1)

        print(f"Resolved:  {report.get('resolved', False)}")
        print(f"Attempts:  {report.get('attempts_made', 0)}")
        print(f"Duration:  {report.get('total_duration_ms', 0) / 1000:.2f}s")
        print(f"Tokens:    {report.get('tokens_in', 0)} / {report.get('tokens_out', 0)}")
        print(f"Cost:      ${report.get('cost_usd', 0.0):.4f}")
        print(f"\n{report.get('summary', '')}")
        print(f"\n--- Final diff ---\n{report.get('final_diff', '')}")

    # A green test only means something if the test itself was left alone.
    if test_path.read_text(encoding="utf-8") != TEST:
        raise SystemExit("The healer edited the test instead of the implementation.")

    check = run_test(test_path)
    print(check.stdout.strip() or check.stderr.strip())
    if check.returncode != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
