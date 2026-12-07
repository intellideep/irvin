"""
Parallel swarm: three agents work on one small feature.

Creates backend, frontend, and reviewer agents, composes them with +,
and runs them in parallel mode. The swarm uses isolated worktrees,
merges the candidates, and returns a SwarmReport. The script streams
public swarm events, prints the final report, then runs the demo test
itself to confirm the merged result.

Setup:
    irvin init
    export OPENROUTER_API_KEY=...  # https://openrouter.ai/keys

Run:
    python 07_parallel_swarm.py [workspace]

Demo files are written to <workspace>/swarm_demo and left in place.
Swarm orchestration requires the swarm subsystem to be available.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

from irvin import Agent, IrvinBaseError, Provider, Secret, SwarmReport, irvin_session
from irvin.agent import SwarmRuntimeError

MODEL = "deepseek/deepseek-chat"

BACKEND = '''\
def profile_payload(user: dict) -> dict:
    """Return data needed by the profile card."""
    return {"name": user["name"]}
'''

FRONTEND = '''\
def render_profile(profile: dict) -> str:
    """Render a profile card as HTML."""
    return f"<section class='profile'><h1>{profile['name']}</h1></section>"
'''

TEST = '''\
from backend import profile_payload
from frontend import render_profile

profile = profile_payload({"name": "Ada Lovelace", "plan": "pro"})
assert profile["initials"] == "AL"
assert profile["plan"] == "pro"

html = render_profile(profile)
assert "Ada Lovelace" in html
assert "AL" in html
assert "pro" in html

print("profile workflow passed")
'''

GOAL = (
    "Implement the profile card feature in swarm_demo only. "
    "backend.py must add initials and plan to profile_payload. "
    "frontend.py must render name, initials, and plan. "
    "Do not modify test_profile.py. Make the test pass."
)


def run_test(test_path: Path) -> subprocess.CompletedProcess:
    """Run the demo test and capture its output."""
    return subprocess.run(
        [sys.executable, str(test_path)],
        capture_output=True,
        text=True,
        cwd=str(test_path.parent),
    )


async def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set; export it first.")

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    demo = workspace / "swarm_demo"

    if demo.exists():
        shutil.rmtree(demo)
    demo.mkdir(parents=True, exist_ok=True)

    test_path = demo / "test_profile.py"
    (demo / "backend.py").write_text(BACKEND, encoding="utf-8")
    (demo / "frontend.py").write_text(FRONTEND, encoding="utf-8")
    test_path.write_text(TEST, encoding="utf-8")

    print("Running the baseline test to confirm it fails...")
    baseline = run_test(test_path)
    if baseline.returncode == 0:
        raise SystemExit("The demo test already passes; nothing to build.")
    print(f"Baseline failed as expected:\n{baseline.stderr.strip()}\n")

    async with irvin_session(workspace, budget_usd=0.50) as session:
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

        backend = Agent(
            session=session,
            provider=Provider.OpenRouter,
            api_key=Secret.env("OPENROUTER_API_KEY"),
            model=MODEL,
            role="backend",
            name="backend",
            seeds=["profile_payload"],
            temperature=0.2,
            headers={
                "HTTP-Referer": "https://github.com/intellideep/irvin",
                "X-Title": "Irvin SDK examples",
            },
        )

        frontend = backend.clone_with(
            role="frontend",
            name="frontend",
            seeds=["render_profile"],
        )
        reviewer = backend.clone_with(
            role="reviewer",
            name="reviewer",
            seeds=["profile_payload", "render_profile"],
        )

        team = (backend + frontend + reviewer).with_strategy("parallel")

        print("Starting parallel swarm...\n")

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
            print(f"The swarm terminated with an error: {error}")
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
            raise SystemExit("Swarm ended without a final report.")

        print("\n" + "─" * 60)
        if report.success:
            print("The swarm completed successfully.")
        else:
            print(
                "The swarm finished but did not mark the run as "
                "successful. The merged result may be incomplete."
            )

        print(f"  Duration:  {report.duration_secs:.2f}s")
        print(f"  Branch:    {report.committed_branch or 'none'}")
        if report.merge_summary:
            print(f"  Merge:     {report.merge_summary}")

        print(f"\n  Per-agent results:")
        for name, result in report.agents.items():
            files = ", ".join(result.files_changed) or "none"
            print(
                f"    {name:10} {result.status:8} "
                f"tasks={result.tasks_completed} files=[{files}] "
                f"cost=${result.cost_usd:.4f}"
            )

        metrics = session.metrics
        print(f"\n  Session cost: ${metrics['cost_usd']:.4f}")
        print("─" * 60)

    print("\nRunning independent verification...")

    if test_path.read_text(encoding="utf-8") != TEST:
        raise SystemExit(
            "The swarm modified the test file instead of the "
            "implementation. This is not a valid fix."
        )

    check = run_test(test_path)
    output = check.stdout.strip() or check.stderr.strip()
    print(f"  Test output: {output}")

    if not report.success:
        print(
            "\nThe swarm report did not mark the run as successful. "
            "The merged result may be incomplete."
        )
        raise SystemExit(1)

    if check.returncode != 0:
        print(
            f"\nThe verification test failed with exit code "
            f"{check.returncode}. The merged implementation does "
            f"not satisfy the test requirements."
        )
        raise SystemExit(1)

    print(
        "\nThe profile card feature is complete. Both agents "
        "contributed their changes, the merge succeeded, and the "
        "test passes independently."
    )


if __name__ == "__main__":
    asyncio.run(main())
