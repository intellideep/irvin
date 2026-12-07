"""
Autonomous loop with an external judge: the linter decides when it is done.

Writes a module with three real ruff violations, then runs a Loop whose
verify_command is ruff itself. The loop iterates until ruff exits clean or the
iteration budget runs out; failed attempts go through the agent's healer. The
same command is run again at the end, and the module is executed to confirm
the cleanup did not change what it computes.

Setup:
    irvin init                      # once per project; also sets up Git
    pip install ruff
    export OPENROUTER_API_KEY=...   # https://openrouter.ai/keys

Run:
    python 06_loop_with_custom_verifier.py [workspace]

Demo files are written to <workspace>/lint_demo and left in place so you can
read the cleanup afterwards. Nothing is committed.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import subprocess
import sys
from pathlib import Path

from irvin import Agent, Provider, Secret, irvin_session
from irvin.loops import LoopRuntimeError

MODEL = "deepseek/deepseek-chat"
THRESHOLD = 90
RULES = "F401,F841"

MODULE = '''\
"""Invoice totals."""
import json
import os


def net_total(items: list[tuple[float, int]]) -> float:
    """Return the summed line totals for an invoice."""
    scale = 1.5
    total = 0.0
    for price, quantity in items:
        total += price * quantity
    return total


if __name__ == "__main__":
    print(net_total([(10.0, 2), (2.5, 4)]))
'''


def run(command: list[str]) -> subprocess.CompletedProcess:
    """Run a command and capture its output."""
    return subprocess.run(command, capture_output=True, text=True)


async def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set; export it first.")

    if run([sys.executable, "-m", "ruff", "--version"]).returncode != 0:
        raise SystemExit("ruff is not importable. Install it with: pip install ruff")

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    demo = workspace / "lint_demo"
    demo.mkdir(exist_ok=True)
    module_path = demo / "invoices.py"
    module_path.write_text(MODULE, encoding="utf-8")

    lint = [
        sys.executable, "-m", "ruff", "check",
        "--isolated", "--no-cache", "--ignore-noqa",
        "--select", RULES, str(demo),
    ]

    baseline = run(lint)
    if baseline.returncode == 0:
        raise SystemExit("The demo module is already clean; nothing to fix.")
    if baseline.returncode != 1:
        raise SystemExit(f"The judge itself failed:\n{baseline.stderr.strip()}")
    print(baseline.stdout.strip())

    verify_command = " ".join(shlex.quote(part) for part in lint)

    async with irvin_session(workspace) as session:
        agent = Agent(
            session=session,
            provider=Provider.OpenRouter,
            api_key=Secret.env("OPENROUTER_API_KEY"),
            model=MODEL,
            role="maintainer",
            name="cleaner",
            headers={
                "HTTP-Referer": "https://github.com/intellideep/irvin",
                "X-Title": "Irvin examples",
            },
            budget_usd=0.25,
        )

        loop = agent.as_loop(
            max_iterations=8,
            threshold=THRESHOLD,
            timeout_secs=480,
            auto_commit=False,
            verify_command=verify_command,
        )

        try:
            report = await loop.run(
                f"Make the ruff check pass on {module_path}. Remove the unused "
                "imports and the unused local variable. Do not change what "
                "net_total computes and do not touch the __main__ block."
            )
        except LoopRuntimeError as error:
            raise SystemExit(f"Loop failed: {error}")

        print(f"Success:    {report.success}")
        print(f"Best score: {report.best_score} / {THRESHOLD}")
        print(f"Duration:   {report.duration_secs:.2f}s")

        metrics = session.metrics
        print(f"LLM calls:  {metrics['llm_calls']}")
        print(f"Cost:       ${metrics['cost_usd']:.4f}")

        for item in report.iterations:
            print(f"  #{item.iteration} score={item.score} files={len(item.files_changed)}")

    final = run(lint)
    print(final.stdout.strip())
    behavior = run([sys.executable, str(module_path)])
    print(f"Behavior:   {behavior.stdout.strip() or behavior.stderr.strip()}")

    if final.returncode != 0:
        raise SystemExit("The linter still reports violations.")
    if behavior.stdout.strip() != "30.0":
        raise SystemExit("The cleanup changed the module's behavior.")
    if report.best_score < THRESHOLD:
        raise SystemExit("The loop stopped below the convergence threshold.")


if __name__ == "__main__":
    asyncio.run(main())
