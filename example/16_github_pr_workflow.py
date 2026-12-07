"""
Complete GitHub Pull Request workflow with optional LLM agent integration.

This script demonstrates a full end-to-end cycle: reading a goal, fixing
a bug in a Python module, verifying the fix with a test suite, committing
the changes to a new branch, and opening a draft Pull Request. It supports
two execution modes:

  DETERMINISTIC (default): applies a known-good patch directly.
  AGENT (--agent, requires OPENROUTER_API_KEY): delegates the fix to an
  Irvin Agent powered by an LLM.

Before running this script you need to complete a short list of
pre-requisites. The following walkthrough is written for someone who has
never configured a GitHub App before, and it covers every step from
creating the App to giving the bot write permissions on the repository.

Step 1 — Create the GitHub App
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
1. Log in to GitHub with the account (or organization) that owns the
   repository you want the bot to work on.
2. Go to Settings → Developer settings → GitHub Apps and click
   New GitHub App.
3. Fill in the name, description and the homepage URL. You can leave
   the Callback URL and the webhook fields empty for this demo, because
   the script only performs REST calls; it does not listen for events.
4. Under Repository permissions* grant the following:

   - Contents — Read and write (required to create commits and
     branches).
   - Pull requests — Read and write (required to open a PR).
   - Metadata — Read-only (this is the default and cannot be
     removed).

5. Under Where can this GitHub App be installed? choose Only on this
   account unless you plan to reuse the App across organizations.
6. Click Create GitHub App.

Step 2 — Get the App ID
~~~~~~~~~~~~~~~~~~~~~~~~
Once the App is created you land on its configuration page. At the top
you will see a field called App ID. Copy its numeric value and keep
it safe; you will paste it into the ``APP_ID`` constant below.

Step 3 — Generate the private key
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Scroll down to the *Private keys* section and click **Generate a private
key**. Your browser will download a ``.pem`` file. Open it in a text
editor and copy its full contents, including the lines that read
``-----BEGIN RSA PRIVATE KEY-----`` and ``-----END RSA PRIVATE KEY-----``.
Paste the content between the triple quotes of the ``PRIVATE_KEY``
constant. Treat this file as a secret: do **not** commit it to any
repository.

Step 4 — Install the App on your repository and get the Installation ID
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
On the App's page click Install App in the left sidebar, pick the
repository (or repositories) where you want the bot to work, and confirm
the installation. After you confirm, the URL in your browser changes to
something like:

    https://github.com/settings/installations/12345678

The number at the end is the Installation ID. Copy it into the
``INSTALLATION_ID`` constant below.

Step 5 — Install a keyring backend on your OS (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The SDK uses ``keyring-rs`` under the hood. If a keyring backend is
available it will be preferred; otherwise the script falls back to the
``IRVIN_*`` environment variables exported at the top of this file.
- macOS: no extra step is needed, the Keychain backend is built in.
- Windows: no extra step is needed, the Credential Locker backend is
  built in.
- Linux: install a Secret Service provider. On Debian/Ubuntu this is
  as simple as ``sudo apt install gnome-keyring``, then log out and log
  back in so the daemon starts. On headless servers you can use
  ``keyutils`` or skip keyring entirely and rely on the environment
  variables, which is what this demo does.

Step 6 — Initialize the local git repository
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The script expects the workspace folder (``./my-project`` by default) to
be a real git repository with at least one commit. If the folder does
not exist yet, run:

    mkdir my-project
    cd my-project
    git init -b main
    git commit --allow-empty -m "Initial commit"

The ``--allow-empty`` flag is only needed for the very first commit, so
the SDK has a commit to base new branches on.

Step 7 — Give the bot permission to write to the repository
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Make sure the GitHub App was installed on the exact repository pointed
to by the ``OWNER`` and ``REPO`` constants. If you installed the App on
"All repositories", this is already satisfied. If you installed it on
"Only select repositories", open the installation settings and verify
that your target repository appears in the list. Without write access
the push and the PR creation steps will fail with a 403 error.

Step 8 — Run the script
~~~~~~~~~~~~~~~~~~~~~~~~
Once the constants below are filled in and the repository exists, just
run the file. By default the script performs the whole workflow locally
(fix, test, commit) and stops before pushing.

    python 16_github_pr_workflow.py                 # local fix and commit
    python 16_github_pr_workflow.py --push         # + push and open draft PR
    python 16_github_pr_workflow.py --agent --push # use LLM to find the fix

The script handles working tree hygiene automatically. If you have
uncommitted changes in your repository, it will stash them before
running and restore them when finished. It also ensures the `.irvin/`
metadata directory is added to your `.gitignore`.
"""
from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from irvin import Agent, IrvinGitHubError, Provider, Secret, irvin_session


# Credentials Github APP
APP_ID = ""
INSTALLATION_ID = ""
PRIVATE_KEY = """"""
OWNER = ""
REPO = ""

DEFAULT_WORKSPACE = "./my-project"
MODEL = "deepseek/deepseek-chat"

# Environment variable injection.
os.environ["IRVIN_GITHUB_APP_ID"] = APP_ID
os.environ["IRVIN_GITHUB_INSTALLATION_ID"] = INSTALLATION_ID
os.environ["IRVIN_GITHUB_PRIVATE_KEY"] = PRIVATE_KEY.strip()
os.environ["IRVIN_GITHUB_OWNER"] = OWNER
os.environ["IRVIN_GITHUB_REPO"] = REPO


# Fixtures
BUGGY_MODULE = '''\
def shipping_cost(order_value: float) -> float:
    """Return the shipping cost for an order."""
    return 5.0
'''

FIXED_MODULE = '''\
def shipping_cost(order_value: float) -> float:
    """Return the shipping cost for an order.

    Orders of $50.00 or more ship free; smaller orders cost $5.00.
    """
    if order_value >= 50.0:
        return 0.0
    return 5.0
'''

TEST = '''\
from shipping import shipping_cost

assert shipping_cost(10.0) == 5.0, "small orders pay shipping"
assert shipping_cost(50.0) == 0.0, "50 and above ships free"
assert shipping_cost(120.0) == 0.0, "large orders ship free"
print("shipping tests passed")
'''

GOAL = (
    "Implement free shipping in shipping.py: shipping_cost must "
    "return 0.0 when the order value is 50.0 or more, and 5.0 otherwise. "
    "Do not modify test_shipping.py. Make the test pass."
)


# Helpers
@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def run(command: list[str], cwd: Optional[Path] = None) -> RunResult:
    completed = subprocess.run(
        command, capture_output=True, text=True,
        cwd=str(cwd) if cwd else None,
    )
    return RunResult(completed.returncode, completed.stdout, completed.stderr)


def log(step: str, detail: str = "") -> None:
    prefix = f"[{step}]"
    print(f"{prefix:<14} {detail}" if detail else prefix)


STASH_MARKER = "irvin_demo_auto"


def stash_ref_tag() -> str:
    return f"{STASH_MARKER}_{int(time.time() * 1000)}"


def ensure_gitignore(workspace: Path) -> None:
    """Make sure .irvin/ is gitignored to prevent auto-stash conflicts."""
    ignore_path = workspace / ".gitignore"
    entry = ".irvin/"
    try:
        existing = ignore_path.read_text(encoding="utf-8") if ignore_path.exists() else ""
    except OSError:
        existing = ""
    if entry in existing.splitlines() or entry in existing:
        return
    sep = "" if not existing or existing.endswith("\n") else "\n"
    try:
        with ignore_path.open("a", encoding="utf-8") as f:
            f.write(f"{sep}{entry}\n")
        log("gitignore", f"added '{entry}' to {ignore_path.name}")
    except OSError as exc:
        log("gitignore", f"could not update {ignore_path.name}: {exc}")


def auto_stash_if_dirty(workspace: Path) -> Optional[str]:
    """If the working tree has any changes, stash them under a unique tag."""
    status = run(["git", "-C", str(workspace), "status", "--porcelain"])
    if not status.ok or not status.stdout.strip():
        return None

    tag = stash_ref_tag()
    pushed = run(["git", "-C", str(workspace), "stash", "push", "-u", "-m", tag])
    if not pushed.ok:
        log("stash", f"auto-stash failed: {pushed.stderr.strip()}")
        return None
    log("stash", f"auto-stashed dirty tree as '{tag}'")
    return tag


def prepare_tree_for_pop(workspace: Path, original_branch: str) -> None:
    """Reset the working tree so `git stash pop` applies cleanly."""
    run(["git", "-C", str(workspace), "checkout", original_branch])
    run(["git", "-C", str(workspace), "reset", "--hard", "HEAD"])
    run(["git", "-C", str(workspace), "clean", "-fd", "-e", ".irvin"])


def restore_stash(workspace: Path, tag: str, original_branch: str) -> None:
    """Pop the stash created at startup."""
    prepare_tree_for_pop(workspace, original_branch)

    listing = run(["git", "-C", str(workspace), "stash", "list"])
    if not listing.ok:
        return

    target: Optional[str] = None
    for line in listing.stdout.splitlines():
        if tag in line:
            target = line.split(":", 1)[0]
            break

    if target is None:
        return

    popped = run(["git", "-C", str(workspace), "stash", "pop", target])
    if popped.ok:
        log("stash", f"restored '{tag}' to working tree")
    else:
        log("stash", f"could not pop '{target}' cleanly. Original changes are still saved.")

# Fix strategies.
def apply_deterministic_fix(target: Path) -> str:
    target.write_text(FIXED_MODULE, encoding="utf-8")
    return "deterministic"


async def apply_agent_fix(
    session,
    target: Path,
    test_command: list[str],
) -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        log("agent", "OPENROUTER_API_KEY missing -> deterministic fallback")
        apply_deterministic_fix(target)
        return "agent-fallback"

    agent = Agent(
        session=session,
        provider=Provider.OpenRouter,
        api_key=Secret.env("OPENROUTER_API_KEY"),
        model=MODEL,
        role="backend",
        name="shipper",
        verify_command=" ".join(shlex.quote(p) for p in test_command),
        budget_usd=0.25,
        headers={
            "HTTP-Referer": "https://github.com/intellideep/irvin",
            "X-Title": "Irvin examples",
        },
    )
    try:
        result = await agent.run(GOAL, timeout_secs=240)
    except Exception as exc:
        log("agent", f"{type(exc).__name__}: {exc} -> deterministic fallback")
        apply_deterministic_fix(target)
        return "agent-fallback"

    log("agent", f"{result.status}  files={result.files_changed}  cost=${result.cost_usd:.4f}")
    if result.status == "success":
        return "agent"
    apply_deterministic_fix(target)
    return "agent-fallback"


# Git and GitHub helpers (best-effort, never fatal).
def ensure_branch(workspace: Path, base_branch: str) -> Optional[str]:
    branch = f"irvin-demo-{uuid.uuid4().hex[:8]}"
    created = run(["git", "-C", str(workspace), "checkout", "-b", branch])
    if created.ok:
        log("branch", f"{branch} (base: {base_branch})")
        return branch
    log("branch", f"could not create {branch}: {created.stderr.strip() or 'unknown error'}")
    return None


async def safe_commit(session, message: str) -> Optional[str]:
    try:
        oid = await session.git.commit(message)
    except Exception as exc:
        log("commit", f"failed: {exc}")
        return None
    short = oid[:8] if oid else "unknown"
    log("commit", short)
    return short


async def safe_push(session, remote: str, branch: str) -> bool:
    try:
        await session.git.push(remote, branch)
    except Exception as exc:
        log("push", f"skipped ({type(exc).__name__}: {exc})")
        return False
    log("push", f"{remote}/{branch}")
    return True


async def safe_create_pr(
    session,
    title: str,
    body: str,
    head: str,
    base: str,
) -> Optional[object]:
    try:
        if not session.github.is_authenticated():
            log("pr", "skipped (no GitHub App credentials)")
            return None
        pr = await session.github.create_pr(
            title=title, body=body, head=head, base=base, draft=True,
        )
    except IrvinGitHubError as exc:
        log("pr", f"skipped ({exc})")
        return None
    except Exception as exc:
        log("pr", f"skipped ({type(exc).__name__}: {exc})")
        return None
    log("pr", f"#{pr.number} ({pr.state}) {pr.html_url}")
    return pr


async def main() -> None:
    args = sys.argv[1:]
    positional = [a for a in args if not a.startswith("--")]
    flags = {a for a in args if a.startswith("--")}

    push = "--push" in flags
    use_agent = "--agent" in flags

    workspace = Path(positional[0] if positional else DEFAULT_WORKSPACE).resolve()

    log("workspace", str(workspace))
    log("mode", "agent" if use_agent else "deterministic")
    log("push", "yes" if push else "no (use --push to enable)")
    print()

    if not (workspace / ".git").is_dir():
        sys.exit(
            f"'{workspace}' is not a git repository.\n"
            f"Run: cd {workspace} && git init && git commit --allow-empty -m init"
        )
    log("git-repo", "detected")

    ensure_gitignore(workspace)

    current = run(["git", "-C", str(workspace), "rev-parse", "--abbrev-ref", "HEAD"])
    original_branch = current.stdout.strip() if current.ok else "main"

    stash_tag = auto_stash_if_dirty(workspace)

    try:
        async with irvin_session(workspace) as session:
            status = await session.git.status()
            base_branch = status.branch or original_branch or "main"
            log("base-branch", base_branch)

            if not session.github.is_authenticated():
                sys.exit("GitHub App is not authenticated. Check IRVIN_GITHUB_* env vars.")
            log("github-auth", "authenticated")

            module_path = workspace / "shipping.py"
            test_path = workspace / "test_shipping.py"
            module_path.write_text(BUGGY_MODULE, encoding="utf-8")
            test_path.write_text(TEST, encoding="utf-8")
            log("fixtures", f"wrote {module_path.name} and {test_path.name}")

            test_command = [sys.executable, str(test_path)]
            baseline = run(test_command, cwd=workspace)
            if baseline.ok:
                sys.exit("Baseline test already passes; nothing to demonstrate.")
            log("baseline", "test fails as expected:")
            for line in (baseline.stderr.strip() or baseline.stdout.strip()).splitlines():
                print(f"    {line}")

            if use_agent:
                strategy = await apply_agent_fix(session, module_path, test_command)
            else:
                apply_deterministic_fix(module_path)
                strategy = "deterministic"
            log("fix", f"applied ({strategy})")

            check = run(test_command, cwd=workspace)
            if not check.ok:
                log("verify", f"still failing after {strategy}; retrying deterministic patch")
                apply_deterministic_fix(module_path)
                strategy = f"{strategy}+retry"
                check = run(test_command, cwd=workspace)
            if not check.ok:
                sys.exit(
                    "Test still fails after self-healing retry. Stderr:\n"
                    + (check.stderr or check.stdout)
                )
            log("verify", check.stdout.strip() or "test passed")

            branch = ensure_branch(workspace, base_branch) or base_branch
            commit_msg = f"demo: free-shipping threshold ({strategy})"
            oid = await safe_commit(session, commit_msg)
            if oid is None:
                sys.exit("Commit failed; aborting before push/PR.")

            if not push:
                log("done", f"commit {oid} on {branch}. Re-run with --push to publish.")
                print()
                return

            pushed = await safe_push(session, "origin", branch)
            if not pushed:
                log("done", f"commit {oid} kept local; push failed, skipping PR.")
                print()
                return

            pr_body = (
                f"{GOAL}\n\n"
                f"Fix strategy: {strategy}\n"
                f"Verification: test_shipping.py passes after the change.\n"
                f"Base branch: {base_branch}\n"
            )
            await safe_create_pr(
                session,
                title="Add free shipping threshold",
                body=pr_body,
                head=branch,
                base=base_branch,
            )
            log("done", f"commit {oid} on {branch}")
            print()

    finally:
        if stash_tag:
            restore_stash(workspace, stash_tag, original_branch)


if __name__ == "__main__":
    asyncio.run(main())
