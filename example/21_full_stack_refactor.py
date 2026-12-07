"""
Full-stack refactor: understand, iterate, validate, commit, and open a PR.

Indexes the code graph to inspect the symbols that will change, runs a
bounded loop that refactors a hardcoded secret into environment
configuration, checks the final implementation with Guardian, commits the
result on a feature branch, and optionally pushes the branch and opens a
draft pull request.

Setup:
    irvin init
    irvin guardian init           # optional; the script adds the secret rule if missing
    export OPENROUTER_API_KEY=...
    export GITHUB_PUSH_TOKEN=...  # optional; only for HTTPS remotes with --push

Run:
    python 21_full_stack_refactor.py [workspace]          # stop after the commit
    python 21_full_stack_refactor.py [workspace] --push   # push and open the PR

The working tree must be clean because git.commit() stages every change.
If the script adds the Guardian rule, the YAML config may be part of the
commit. The branch and commit are left in place; delete them when done.
GitHub PR creation requires the GitHub App login and a default repository.
"""

from __future__ import annotations

import asyncio
import difflib
import os
import shlex
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path

from irvin import Agent, IrvinGitHubError, Provider, Secret, irvin_session
from irvin.guardian import GuardianRule
from irvin.loops import LoopRuntimeError

MODEL = "deepseek/deepseek-chat"

CONFIG_FILE = "irvin_refactor_config.py"
CLIENT_FILE = "irvin_refactor_client.py"
TEST_FILE = "irvin_refactor_test.py"

CONFIG = '''\
API_KEY = "demo-secret-123456"


def get_api_key() -> str:
    """Return the API key."""
    return API_KEY
'''

CLIENT = '''\
from irvin_refactor_config import get_api_key


def build_auth_header() -> dict[str, str]:
    """Return an authorization header."""
    return {"Authorization": f"Bearer {get_api_key()}"}
'''

TEST = '''\
import os

from irvin_refactor_config import get_api_key
from irvin_refactor_client import build_auth_header

os.environ["REFRACTOR_API_KEY"] = "env-secret-999"

assert get_api_key() == "env-secret-999"
assert build_auth_header() == {"Authorization": "Bearer env-secret-999"}
print("refactor tests passed")
'''

GOAL = (
    "Refactor irvin_refactor_config.py so get_api_key returns the value of "
    "the REFRACTOR_API_KEY environment variable and contains no hardcoded "
    "secret. Keep irvin_refactor_client.py working. Do not modify "
    "irvin_refactor_test.py. Make the test pass."
)

GUARDIAN_RULE = GuardianRule(
    id="no-hardcoded-secrets",
    description="Detects hardcoded API keys, passwords, and tokens",
    severity="error",
    pattern={
        "type": "regex",
        "pattern": r'''(?i)(password|secret|api_key|apikey|token)\s*[:=]\s*['"][^'"]{8,}['"]''',
    },
    file_glob="*.py",
    suggested_fix="Read secrets from environment variables or a secret manager.",
)


def run(command: list[str]) -> subprocess.CompletedProcess:
    """Run a command and capture its output."""
    return subprocess.run(command, capture_output=True, text=True)


def addition_diff(path: str, content: str) -> str:
    """Build a unified diff that treats the final file as a pure addition."""
    return f"diff --git a/{path} b/{path}\n" + "".join(
        difflib.unified_diff(
            [],
            content.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


async def main() -> None:
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    push = "--push" in sys.argv

    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set; export it first.")

    workspace = Path(positional[0] if positional else ".").resolve()

    async with irvin_session(workspace, budget_usd=0.75) as session:
        status = await session.git.status()
        if status.has_changes:
            raise SystemExit(
                "Working tree is not clean; commit or stash first. "
                "git.commit() stages every change, not just the demo files."
            )
        base_branch = status.branch
        if base_branch in ("", "unknown"):
            raise SystemExit("Could not determine the current branch.")

        if push:
            if not session.github.is_authenticated():
                raise SystemExit("GitHub App credentials missing. Run: irvin github login")
            try:
                await session.github.list_prs("open")
            except IrvinGitHubError as error:
                raise SystemExit(f"Cannot reach the default repository: {error}")

        branch = f"irvin-refactor-{uuid.uuid4().hex[:8]}"
        created = run(["git", "-C", str(workspace), "switch", "-c", branch])
        if created.returncode != 0:
            raise SystemExit(f"Could not create the branch: {created.stderr.strip()}")

        test_path = workspace / TEST_FILE
        (workspace / CONFIG_FILE).write_text(CONFIG, encoding="utf-8")
        (workspace / CLIENT_FILE).write_text(CLIENT, encoding="utf-8")
        test_path.write_text(TEST, encoding="utf-8")

        test_command = [sys.executable, str(test_path)]
        baseline = run(test_command)
        if baseline.returncode == 0:
            raise SystemExit("The demo test already passes; nothing to refactor.")
        print(baseline.stderr.strip())

        indexed = await session.graph.index_repository(["py"])
        nodes = await session.graph.query(
            seeds=["get_api_key", "build_auth_header"],
            depth=2,
        )
        print(f"Indexed {indexed} Python files; graph nodes around targets: {len(nodes)}")
        if not nodes:
            raise SystemExit("Graph query returned no nodes; indexing may have failed.")
        for file_path, count in Counter(node.file_path for node in nodes).most_common(5):
            print(f"  {file_path}: {count}")

        rules = await session.guardian.list_rules()
        if not any(rule.id == GUARDIAN_RULE.id for rule in rules):
            await session.guardian.add_rule(GUARDIAN_RULE)
            print("Added no-hardcoded-secrets rule to .irvin/guardian_rules.yaml")

        verify_command = " ".join(shlex.quote(part) for part in test_command)
        agent = Agent(
            session=session,
            provider=Provider.OpenRouter,
            api_key=Secret.env("OPENROUTER_API_KEY"),
            model=MODEL,
            role="backend",
            name="refactorer",
            seeds=["get_api_key", "build_auth_header"],
            temperature=0.1,
            headers={
                "HTTP-Referer": "https://github.com/intellideep/irvin",
                "X-Title": "Irvin examples",
            },
        )

        loop = agent.as_loop(
            max_iterations=6,
            threshold=70,
            timeout_secs=600,
            auto_commit=False,
            enable_learning=False,
            verify_command=verify_command,
        )

        try:
            report = await loop.run(GOAL)
        except LoopRuntimeError as error:
            raise SystemExit(f"Loop failed: {error}")

        print(
            f"Loop: success={report.success} "
            f"best_score={report.best_score} "
            f"duration={report.duration_secs:.2f}s"
        )
        print(f"Session cost: ${session.metrics['cost_usd']:.4f}")

        if test_path.read_text(encoding="utf-8") != TEST:
            raise SystemExit("The loop edited the test instead of the implementation.")
        check = run(test_command)
        print(check.stdout.strip() or check.stderr.strip())
        if not report.success or check.returncode != 0:
            raise SystemExit("The loop did not converge on a passing test.")

        for file_path in (CONFIG_FILE, CLIENT_FILE):
            content = (workspace / file_path).read_text(encoding="utf-8")
            validation = await session.guardian.validate_diff(
                addition_diff(file_path, content)
            )
            if not validation.is_safe:
                print(f"Guardian rejected {file_path}:")
                for violation in validation.guardian_violations:
                    print(f"  - {violation}")
                raise SystemExit(1)
        print("Guardian accepted the final implementation.")

        oid = await session.git.commit(
            "Refactor secret handling to environment configuration"
        )
        print(f"Committed {oid[:8]} on {branch} (base: {base_branch})")

        if not push:
            print("Run again with --push to push the branch and open a draft PR.")
            return

        if not await session.git.push(remote="origin", branch=branch):
            raise SystemExit("Push failed. Check the remote and its credentials.")

        pr = await session.github.create_pr(
            title="Refactor secret handling to environment configuration",
            body=(
                f"{GOAL}\n\n"
                f"Graph nodes inspected: {len(nodes)}\n"
                f"Loop best score: {report.best_score}\n"
                "Guardian: accepted the final implementation\n"
                "Verification: irvin_refactor_test.py passes after the change.\n"
                f"Session cost: ${session.metrics['cost_usd']:.4f}\n"
            ),
            head=branch,
            base=base_branch,
            draft=True,
        )
        print(f"PR #{pr.number} ({pr.state}): {pr.html_url}")


if __name__ == "__main__":
    asyncio.run(main())
