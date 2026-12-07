"""
Changelog: read the impact record an agent run leaves behind.

Runs one verified code task, then reads the changelog entries the write
pipeline produced: who made the change, which command, how many files,
the risk level, and the original goal. For the newest entry carrying a
change_id, it asks the changelog subsystem for the full narrative.

Setup:
    irvin init
    export OPENROUTER_API_KEY=...  # https://openrouter.ai/keys

Run:
    python 19_changelog_impact.py [workspace]

The changelog API is read-only: entries are recorded by the engine's
write pipeline, not by this script. Narrative generation runs inside the
engine and may need provider credentials configured at the engine level;
a failure there is reported rather than hidden. Demo files are written
to <workspace>/changelog_demo and left in place.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import subprocess
import sys
from pathlib import Path

from irvin import Agent, IrvinBaseError, Provider, Secret, irvin_session
from irvin.changelog import ChangelogEntry

MODEL = "deepseek/deepseek-chat"

PRICING = '''\
def with_tax(cents: int) -> int:
    """Return the amount including 21% tax."""
    return cents
'''

INVOICE = '''\
from pricing import with_tax


def invoice_total(cents: int) -> int:
    """Return the invoice total including tax."""
    return with_tax(cents)
'''

TEST = '''\
from pricing import with_tax
from invoice import invoice_total

assert with_tax(0) == 0, "zero stays zero"
assert with_tax(100) == 121, "100 cents plus 21% is 121"
assert with_tax(1000) == 1210, "1000 cents plus 21% is 1210"
assert invoice_total(100) == 121, "the caller sees the taxed amount"
print("pricing tests passed")
'''

GOAL = (
    "Implement with_tax in changelog_demo/pricing.py so it adds 21% tax "
    "to an amount in integer cents, rounded to the nearest cent. "
    "Do not modify changelog_demo/test_pricing.py. Make the test pass."
)


def run(command: list[str]) -> subprocess.CompletedProcess:
    """Run a command and capture its output."""
    return subprocess.run(command, capture_output=True, text=True)


def show(entry: ChangelogEntry) -> None:
    """Print one changelog entry with its impact metadata."""
    print(f"\n  {entry.timestamp}  {entry.actor}  {entry.command}")
    print(f"    risk:     {entry.risk_level}")
    print(f"    files:    {entry.files_modified}")
    print(f"    goal:     {entry.goal[:80]}")
    print(f"    change_id:{entry.change_id or '(none)'}")
    if entry.link:
        print(f"    link:     {entry.link}")


async def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set; export it first.")

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    demo = workspace / "changelog_demo"
    demo.mkdir(exist_ok=True)
    test_path = demo / "test_pricing.py"
    (demo / "pricing.py").write_text(PRICING, encoding="utf-8")
    (demo / "invoice.py").write_text(INVOICE, encoding="utf-8")
    test_path.write_text(TEST, encoding="utf-8")

    test_command = [sys.executable, str(test_path)]
    baseline = run(test_command)
    if baseline.returncode == 0:
        raise SystemExit("The demo test already passes; nothing to change.")
    print(baseline.stderr.strip())

    async with irvin_session(workspace) as session:
        indexed = await session.graph.index_repository(["py"])
        print(f"Indexed {indexed} Python files for impact analysis.")

        before = await session.changelog.get_entries(limit=1)

        agent = Agent(
            session=session,
            provider=Provider.OpenRouter,
            api_key=Secret.env("OPENROUTER_API_KEY"),
            model=MODEL,
            role="backend",
            name="taxes",
            verify_command=" ".join(shlex.quote(part) for part in test_command),
            budget_usd=0.25,
            headers={
                "HTTP-Referer": "https://github.com/intellideep/irvin",
                "X-Title": "Irvin examples",
            },
        )

        result = await agent.run(GOAL, timeout_secs=240)
        print(f"\nAgent: {result.status}  files={result.files_changed}  cost=${result.cost_usd:.4f}")

        after = await session.changelog.get_entries(limit=10)
        added = max(0, after.total_count - before.total_count)
        fresh = after.entries[:added]

        print(f"Changelog entries: {before.total_count} -> {after.total_count}")
        if not fresh:
            raise SystemExit(
                "The run produced no changelog entry. This build may not "
                "record changes, or the record was written elsewhere."
            )
        for entry in fresh:
            show(entry)

        target = next((e for e in fresh if e.change_id), None)
        if target is None:
            print("\nNo entry carries a change_id; narrative generation needs one.")
        else:
            print(f"\n--- Narrative for {target.change_id} ---")
            try:
                print(await session.changelog.generate_narrative(target.change_id))
            except IrvinBaseError as error:
                print(f"Narrative unavailable: {error}")
                print("The engine generates it; check its provider configuration.")

    if test_path.read_text(encoding="utf-8") != TEST:
        raise SystemExit("The agent edited the test instead of the implementation.")
    check = run(test_command)
    print(check.stdout.strip() or check.stderr.strip())
    if result.status != "success" or check.returncode != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
