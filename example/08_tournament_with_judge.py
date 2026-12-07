"""
Tournament: two candidates compete, a different provider judges.

Writes a small checkout module with a missing coupon rule and a test
that requires it. Two OpenRouter candidates implement the same goal in
isolated worktrees. A Gemini judge evaluates the candidates blindly and
refines the top entries for up to two rounds. The script streams public
swarm events, prints the winner, then runs the test itself.

Setup:
    irvin init
    export OPENROUTER_API_KEY=...  # https://openrouter.ai/keys
    export GEMINI_API_KEY=...      # https://aistudio.google.com/apikey

Run:
    python 08_tournament_with_judge.py [workspace]

Demo files are written to <workspace>/tournament_demo and left in place.
Swarm orchestration requires the swarm subsystem to be available.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from irvin import Agent, IrvinBaseError, Provider, Secret, SwarmReport, irvin_session
from irvin.agent import SwarmRuntimeError

DEEPSEEK_MODEL = "deepseek/deepseek-chat"
GPT_MODEL = "openai/gpt-6"
JUDGE_MODEL = "gemini-3.8-flash"

MODULE = '''\
def checkout_total(items: list[tuple[float, int]], coupon: str = "") -> float:
    """Return the total for items. SAVE10 gives 10% off."""
    total = 0.0
    for price, quantity in items:
        total += price * quantity
    return total
'''

TEST = '''\
from checkout import checkout_total

items = [(10.0, 2), (5.0, 1)]
assert checkout_total(items) == 25.0
assert checkout_total(items, "SAVE10") == 22.5
assert checkout_total(items, "UNKNOWN") == 25.0
print("checkout tests passed")
'''

GOAL = (
    "Implement checkout_total in tournament_demo/checkout.py so the SAVE10 "
    "coupon takes 10% off the subtotal. Unknown or empty coupons leave the "
    "total unchanged. Do not modify tournament_demo/test_checkout.py. "
    "Make the test pass."
)


def run_test(test_path: Path) -> subprocess.CompletedProcess:
    """Run the demo test and capture its output.

    The working directory is pinned to the folder that contains the
    checkout module so that ``from checkout import checkout_total``
    resolves correctly regardless of where this script is invoked from.
    """
    return subprocess.run(
        [sys.executable, str(test_path)],
        capture_output=True,
        text=True,
        cwd=str(test_path.parent),
    )


async def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set; export it first.")
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is not set; export it first.")

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    demo = workspace / "tournament_demo"

    if demo.exists():
        shutil.rmtree(demo)
    demo.mkdir(parents=True, exist_ok=True)

    test_path = demo / "test_checkout.py"
    (demo / "checkout.py").write_text(MODULE, encoding="utf-8")
    test_path.write_text(TEST, encoding="utf-8")

    print("Running the baseline test to confirm it fails...")
    baseline = run_test(test_path)
    if baseline.returncode == 0:
        raise SystemExit("The demo test already passes; nothing to compete on.")
    print(f"Baseline failed as expected:\n{baseline.stderr.strip()}\n")

    verify_command = f"{shlex.quote(sys.executable)} {shlex.quote(str(test_path))}"

    async with irvin_session(workspace, budget_usd=0.75) as session:
        try:
            indexed = await session.graph.index_repository(["py"])
            print(f"Indexed {indexed} Python files for swarm context.")
        except Exception:
            print("Could not index the code graph; continuing without it.")

        if not session.swarm.is_available():
            raise SystemExit(
                "Swarm orchestrator is unavailable; "
                "check license, graph, and engine health."
            )

        deepseek = Agent(
            session=session,
            provider=Provider.OpenRouter,
            api_key=Secret.env("OPENROUTER_API_KEY"),
            model=DEEPSEEK_MODEL,
            role="backend",
            name="deepseek",
            seeds=["checkout_total"],
            temperature=0.3,
            share_memory=False,
            share_engrams=False,
            share_skills=False,
            verify_command=verify_command,
            headers={
                "HTTP-Referer": "https://github.com/intellideep/irvin",
                "X-Title": "Irvin SDK examples",
            },
        )

        gpt = deepseek.clone_with(
            model=GPT_MODEL,
            name="gpt",
            temperature=0.0,
        )

        judge = Agent(
            session=session,
            provider=Provider.Gemini,
            api_key=Secret.env("GEMINI_API_KEY"),
            model=JUDGE_MODEL,
            role="judge",
            name="judge",
            temperature=0.0,
        )

        team = (
            (deepseek + gpt)
            .judged_by(judge)
            .with_strategy("tournament", max_rounds=2)
        )

        print("Starting tournament with judge...\n")

        report = None
        try:
            async for event in team.stream(GOAL):
                kind = event.get("type", "unknown")
                agent = event.get("agent_id") or event.get("agent_name") or ""

                if kind in (
                    "started",
                    "agent_started",
                    "agent_completed",
                    "agent_failed",
                    "conflict_detected",
                ):
                    print(f"  {kind:18} {agent}")

                if kind == "completed":
                    report = SwarmReport.from_dict(event)
        except SwarmRuntimeError as error:
            print(f"The tournament terminated with an error: {error}")
            raise SystemExit(1)
        except IrvinBaseError as error:
            print(f"The engine reported an error ({error.category}): {error}")
            if error.is_retryable:
                print(
                    "This error is transient. A retry might succeed "
                    "without any changes to the code."
                )
            raise SystemExit(1)

        if report is None:
            raise SystemExit("Tournament ended without a final report.")

        print("\n" + "─" * 60)
        if report.success:
            print("The tournament completed successfully.")
        else:
            print(
                "The tournament finished but did not mark the run as "
                "successful. The merged result may be incomplete."
            )

        print(f"  Winner:    {report.winner or 'none'}")
        print(f"  Duration:  {report.duration_secs:.2f}s")
        print(f"  Branch:    {report.committed_branch or 'none'}")
        if report.merge_summary:
            print(f"  Merge:     {report.merge_summary}")

        print(f"\n  Per-candidate results:")
        for agent in (deepseek, gpt):
            result = report.agents.get(agent.name)
            if result is None:
                print(f"    {agent.name:10} no result")
                continue
            files = ", ".join(result.files_changed) or "none"
            print(
                f"    {agent.name:10} {result.status:8} "
                f"tasks={result.tasks_completed} files=[{files}] "
                f"cost=${result.cost_usd:.4f}"
            )

        metrics = session.metrics
        print(f"\n  Session cost: ${metrics['cost_usd']:.4f}")
        print("─" * 60)

    print("\nRunning independent verification...")

    if test_path.read_text(encoding="utf-8") != TEST:
        raise SystemExit(
            "The tournament modified the test file instead of the "
            "implementation. This is not a valid fix."
        )

    check = run_test(test_path)
    output = check.stdout.strip() or check.stderr.strip()
    print(f"  Test output: {output}")

    if not report.success:
        print(
            "\nThe tournament report did not mark the run as successful. "
            "The merged result may be incomplete."
        )
        raise SystemExit(1)

    if report.winner is None:
        print("\nThe tournament did not select a winner.")
        raise SystemExit(1)

    if check.returncode != 0:
        print(
            f"\nThe verification test failed with exit code "
            f"{check.returncode}. The winning implementation does "
            f"not satisfy the test requirements."
        )
        raise SystemExit(1)

    print(
        f"\nThe tournament is complete. {report.winner} won, the "
        f"implementation passes the test independently, and the "
        f"checkout feature works correctly."
    )


if __name__ == "__main__":
    asyncio.run(main())
