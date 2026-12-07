"""
Autonomous loop: refactor a hardcoded dependency until the test passes.

This demo creates a small module that hardcodes an SMTP connection and a
test that expects the mail client to be injected as a parameter. The test
fails on the first run, and the failure becomes the starting signal for
an autonomous loop.

The loop wraps a single Gemini agent and iterates up to ten times. Each
cycle plans a change, edits the file, and scores the result against the
verification command. Failed cycles are routed through the agent's own
healer subsystem, which diagnoses the error and proposes a new patch.
The loop stops when the evaluation score reaches the convergence
threshold or when the iteration budget runs out.

After the loop finishes, the script runs the test one more time outside
the engine to confirm the outcome independently. It also checks that the
test file was not modified by the agent, because a green test only means
something when the test itself was left alone.

Setup:
    irvin init                 # once per project; also sets up Git
    export GEMINI_API_KEY=...  # https://aistudio.google.com/apikey

Run:
    python 05_autonomous_loop.py [workspace]   # defaults to the current directory

Skill synthesis requires an active Pro license and several similar
successes within a short window, so a single run usually records
candidates rather than producing new patterns.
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
from irvin.loops import LoopRuntimeError

THRESHOLD = 90

MODULE = '''\
"""Welcome notifications."""
import smtplib


def send_welcome(email: str) -> str:
    """Send a welcome message over a hardcoded SMTP connection."""
    client = smtplib.SMTP("localhost")
    client.sendmail("noreply@example.com", email, "Welcome")
    client.quit()
    return f"sent to {email}"
'''

TEST = '''\
from notifications import send_welcome


class FakeMailer:
    def __init__(self):
        self.sent = []

    def sendmail(self, sender, recipient, body):
        self.sent.append((sender, recipient, body))

    def quit(self):
        pass


mailer = FakeMailer()
result = send_welcome("ada@example.com", mailer)
assert mailer.sent, "send_welcome must use the injected client"
assert mailer.sent[0][1] == "ada@example.com"
assert "ada@example.com" in result
print("notification tests passed")
'''


def run_test(test_path: Path) -> subprocess.CompletedProcess:
    """Run the test script and capture its output.

    The working directory is pinned to the folder that contains the
    module under test so that ``from notifications import send_welcome``
    resolves correctly regardless of where this script is invoked from.
    Without this, Python would raise ``ModuleNotFoundError`` and the
    loop would waste iterations chasing a ghost import error instead
    of fixing the actual dependency injection problem.
    """
    return subprocess.run(
        [sys.executable, str(test_path)],
        capture_output=True,
        text=True,
        cwd=str(test_path.parent),
    )


async def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY is not set. Export it before running this demo: "
            "https://aistudio.google.com/apikey"
        )

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    demo = workspace / "loop_demo"

    if demo.exists():
        shutil.rmtree(demo)
    demo.mkdir(parents=True, exist_ok=True)

    test_path = demo / "test_notifications.py"
    (demo / "notifications.py").write_text(MODULE, encoding="utf-8")
    test_path.write_text(TEST, encoding="utf-8")

    print("Running the baseline test to confirm it fails...")
    baseline = run_test(test_path)
    if baseline.returncode == 0:
        raise SystemExit(
            "The demo test already passes. There is nothing to refactor."
        )
    print(f"Baseline failed as expected:\n{baseline.stderr.strip()}\n")

    verify_command = f"{shlex.quote(sys.executable)} {shlex.quote(str(test_path))}"

    async with irvin_session(workspace) as session:
        try:
            indexed = await session.graph.index_repository(["py"])
            print(f"Indexed {indexed} Python files into the code graph.")
        except Exception:
            print("Could not index the code graph; continuing without it.")

        agent = Agent(
            session=session,
            provider=Provider.Gemini,
            api_key=Secret.env("GEMINI_API_KEY"),
            model="gemini-3.8-flash",
            role="backend",
            name="agent-1",
            ssm_recurrent=True,
            budget_usd=0.25,
        )

        loop = agent.as_loop(
            max_iterations=10,
            threshold=THRESHOLD,
            timeout_secs=600,
            auto_commit=False,
            enable_learning=True,
            verify_command=verify_command,
        )

        skills_before = session.skills.skill_count()

        goal = (
            "Refactor loop_demo/notifications.py so send_welcome takes the "
            "mail client as a parameter instead of creating an SMTP "
            "connection inside the function. Keep the return value. "
            "Do not modify loop_demo/test_notifications.py."
        )

        print(f"Starting autonomous loop (threshold={THRESHOLD}, max 10 iterations)...\n")

        try:
            report = await loop.run(goal)
        except LoopRuntimeError as error:
            print(f"The loop terminated with an error: {error}")
            raise SystemExit(1)
        except IrvinBaseError as error:
            print(f"The engine reported an error ({error.category}): {error}")
            if error.is_retryable:
                print(
                    "This error is transient. A retry might succeed without "
                    "any changes to the code."
                )
            raise SystemExit(1)

        print("─" * 60)
        if report.success:
            print(
                f"The loop converged successfully in "
                f"{report.total_iterations} iteration(s)."
            )
        else:
            print(
                f"The loop exhausted its budget without reaching the "
                f"target score of {THRESHOLD}."
            )

        print(f"  Best score:       {report.best_score} / {THRESHOLD}")
        print(f"  Avg integrity:    {report.avg_integrity:.2f}")
        print(f"  Total duration:   {report.duration_secs:.2f}s")

        metrics = session.metrics
        print(f"  LLM calls:        {metrics['llm_calls']}")
        print(f"  Session cost:     ${metrics['cost_usd']}")

        if report.iterations:
            print(f"\n  Iteration history:")
            for item in report.iterations:
                status = "ok" if item.is_successful else "healed"
                files = ", ".join(item.files_changed) or "none"
                print(
                    f"    #{item.iteration}  score={item.score}  "
                    f"integrity={item.integrity:.2f}  "
                    f"status={status}  files=[{files}]"
                )
        else:
            print("\n  No per-iteration history was provided by the engine.")

        skills_after = session.skills.skill_count()
        new_skills = skills_after - skills_before
        if new_skills > 0:
            print(f"\n  Skill synthesis recorded {new_skills} new pattern(s).")
        else:
            print(
                "\n  No new skills were synthesized. The synthesizer needs "
                "several similar successes before it distills a pattern."
            )
        print("─" * 60)

    print("\nRunning independent verification...")

    if test_path.read_text(encoding="utf-8") != TEST:
        raise SystemExit(
            "The agent modified the test file instead of the implementation. "
            "This is not a valid fix."
        )

    check = run_test(test_path)
    output = check.stdout.strip() or check.stderr.strip()
    print(f"  Test output: {output}")

    if check.returncode != 0:
        print(
            f"\nThe verification test failed with exit code "
            f"{check.returncode}. The refactor did not produce a working "
            f"implementation."
        )
        raise SystemExit(1)

    if report.best_score < THRESHOLD:
        print(
            f"\nThe test passes but the loop's best score "
            f"({report.best_score}) never reached the threshold "
            f"({THRESHOLD}). The implementation may be incomplete."
        )
        raise SystemExit(1)

    print(
        f"\nThe refactor is complete. send_welcome now accepts the mail "
        f"client as a parameter, the test passes independently, and the "
        f"loop scored {report.best_score}/{THRESHOLD}."
    )


if __name__ == "__main__":
    asyncio.run(main())
