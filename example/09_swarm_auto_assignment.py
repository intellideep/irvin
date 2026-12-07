"""
Zero-config swarm: give a goal, let the ContextAssigner build the team.

Writes a small profile-card feature with a failing test, indexes the
code graph, then calls orchestrate_and_stream with only the goal. The
ContextAssigner chooses how many agents to spawn and which subgraphs
they receive. The script streams public swarm events, prints the final
SwarmReport, then runs the test itself.

Setup:
    irvin init
    export OPENROUTER_API_KEY=...  # or the key your engine defaults expect

Run:
    python 09_swarm_auto_assignment.py [workspace]
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

from irvin import IrvinBaseError, IrvinSwarmError, SwarmReport, irvin_session

PROVIDER_KEYS = (
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
)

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
    "Implement the profile card feature in auto_swarm_demo only. "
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
    if not any(os.environ.get(key) for key in PROVIDER_KEYS):
        raise SystemExit(
            "No provider key found. Export one of: " + ", ".join(PROVIDER_KEYS)
        )

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    demo = workspace / "auto_swarm_demo"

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
            print(f"Indexed {indexed} Python files for context assignment.")
        except Exception:
            print("Could not index the code graph; the swarm may struggle.")

        if not session.swarm.is_available():
            raise SystemExit(
                "Swarm orchestrator is unavailable; "
                "check license, graph, and engine health."
            )

        print("Starting zero-config swarm (ContextAssigner will build the team)...\n")

        report = None
        try:
            async for event in session.swarm.orchestrate_and_stream(GOAL):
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
                elif kind in ("failed", "cancelled"):
                    print(f"\nThe swarm {kind}: {event.get('error', 'unknown error')}")
                    raise SystemExit(1)

        except IrvinSwarmError as error:
            print(f"The swarm orchestrator failed: {error}")
            raise SystemExit(1)
        except IrvinBaseError as error:
            print(f"Engine error ({error.category}): {error}")
            if error.is_retryable:
                print("This error is transient. A retry might succeed.")
            raise SystemExit(1)

        if report is None:
            raise SystemExit("Swarm ended without a final report.")

        print("\n" + "─" * 60)
        if report.success:
            print("The zero-config swarm completed successfully.")
        else:
            print(
                "The swarm finished but did not mark the run as successful. "
                "The merged result may be incomplete."
            )

        print(f"  Agents spawned: {len(report.agents)}")
        print(f"  Duration:       {report.duration_secs:.2f}s")
        print(f"  Branch:         {report.committed_branch or 'none'}")
        if report.merge_summary:
            print(f"  Merge:          {report.merge_summary}")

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
            "The merged implementation may be incomplete."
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
        "\nThe profile card feature is complete. The ContextAssigner "
        "built the team, the agents contributed their changes, the "
        "merge succeeded, and the test passes independently."
    )


if __name__ == "__main__":
    asyncio.run(main())
