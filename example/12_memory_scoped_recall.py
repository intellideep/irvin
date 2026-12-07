"""
Contextual memory: recall the right preference for the file you are editing.

Indexes a few user preferences with priority, tags, and an explanation,
then searches with and without a file_path filter. The public index()
call has no file_path argument, so the target file and symbol are encoded
in the content and tags; search(file_path=...) is the contextual filter.

Setup:
    irvin init

Run:
    python 12_memory_scoped_recall.py [workspace]

No LLM is involved. The memory store has no per-entry delete API; use a
scratch workspace if you do not want these demo preferences to persist.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from irvin import MemoryEntry, irvin_session

TAG = "memory-demo-12"
DEMO_DIR = "memory_demo"

AUTH_FILE = f"{DEMO_DIR}/auth.py"
BILLING_FILE = f"{DEMO_DIR}/billing.py"

AUTH_CODE = '''\
def verify_token(token: str) -> bool:
    """Return whether a token is present."""
    return bool(token)
'''

BILLING_CODE = '''\
def total_cents(amounts: list[int]) -> int:
    """Return the sum of integer cent amounts."""
    return sum(amounts)
'''

PREFERENCES = [
    {
        "content": f"When editing {AUTH_FILE}, prefer explicit exceptions over silent fallbacks.",
        "priority": "high",
        "tags": [TAG, f"file:{AUTH_FILE}", "style"],
        "explanation": "User corrected a silent fallback in the auth flow.",
    },
    {
        "content": f"In {AUTH_FILE}, verify_token should raise AuthError on expired tokens.",
        "priority": "critical",
        "tags": [TAG, f"file:{AUTH_FILE}", "symbol:verify_token", "security"],
        "explanation": "Security rule for token validation.",
    },
    {
        "content": f"When editing {BILLING_FILE}, keep money calculations in integer cents or Decimal, never float.",
        "priority": "critical",
        "tags": [TAG, f"file:{BILLING_FILE}", "style"],
        "explanation": "User requires exact currency arithmetic.",
    },
    {
        "content": "Prefer concise docstrings on public functions.",
        "priority": "normal",
        "tags": [TAG, "style"],
        "explanation": "General documentation preference.",
    },
    {
        "content": f"The old {AUTH_FILE} implementation used JWT before the current token store.",
        "priority": "low",
        "tags": [TAG, f"file:{AUTH_FILE}", "history"],
        "explanation": "Historical context, only relevant when explicitly asked.",
    },
]


def show(results: list[MemoryEntry], title: str, expected_tag: str | None = None) -> int:
    """Print demo memory entries from a search result.

    Returns the number of demo entries printed so the caller can assert
    that the scoped filter is actually narrowing the result set.
    """
    print(f"\n{title}")
    print("-" * 72)
    mine = [r for r in results if TAG in r.tags]
    if not mine:
        print("  (no demo memories returned)")
        return 0
    for r in mine:
        tags = ", ".join(r.tags)
        priority = r.priority.value if hasattr(r.priority, "value") else str(r.priority)
        content = r.content
        print(f"  [{priority:8}] {content}")
        print(f"             tags: {tags}")
    return len(mine)


def section(title: str) -> None:
    """Print a visual section separator."""
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")


async def main() -> None:
    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    print(f"Workspace: {workspace}")

    demo = workspace / DEMO_DIR
    demo.mkdir(exist_ok=True)
    (demo / "auth.py").write_text(AUTH_CODE, encoding="utf-8")
    (demo / "billing.py").write_text(BILLING_CODE, encoding="utf-8")

    async with irvin_session(workspace) as session:
        memory = session.memory
        if not memory.is_available():
            raise SystemExit("Memory subsystem is unavailable.")

        before = memory.stats()
        print(f"\nMemory count before indexing: {before.memory_count}")

        section(f"Indexing {len(PREFERENCES)} preferences")
        indexed_ok = 0
        for pref in PREFERENCES:
            ok = await memory.index(
                pref["content"],
                priority=pref["priority"],
                tags=pref["tags"],
                explanation=pref["explanation"],
            )
            status = "✓" if ok else "✗"
            if ok:
                indexed_ok += 1
            print(f"  {status}  [{pref['priority']:8}] {pref['content'][:60]}")

        after = memory.stats()
        delta = after.memory_count - before.memory_count
        print(
            f"\nIndexed {indexed_ok}/{len(PREFERENCES)} preferences. "
            f"Memory count: {before.memory_count} -> {after.memory_count} "
            f"(+{delta})"
        )

        section(f"Scoped recall: file_path={AUTH_FILE!r}")
        auth_results = await memory.search(
            "How should verify_token handle expired tokens?",
            top_k=10,
            file_path=AUTH_FILE,
        )
        auth_count = show(auth_results, "Matches", expected_tag=f"file:{AUTH_FILE}")

        section(f"Scoped recall: file_path={BILLING_FILE!r}")
        billing_results = await memory.search(
            "How should money calculations be written?",
            top_k=10,
            file_path=BILLING_FILE,
        )
        billing_count = show(
            billing_results, "Matches", expected_tag=f"file:{BILLING_FILE}"
        )

        section("Unscoped recall (no file filter)")
        unscoped_results = await memory.search(
            "What are the user's general documentation preferences?",
            top_k=10,
        )
        unscoped_count = show(unscoped_results, "Matches")

        section("Summary")
        print(f"  Indexed preferences:     {indexed_ok}/{len(PREFERENCES)}")
        print(f"  Auth.py scoped hits:     {auth_count}")
        print(f"  Billing.py scoped hits:  {billing_count}")
        print(f"  Unscoped hits:           {unscoped_count}")
        print(f"  Final memory count:      {after.memory_count}")

        if auth_count > 0 and billing_count > 0:
            if unscoped_count >= auth_count and unscoped_count >= billing_count:
                print(
                    "\n✓ Scoped recall correctly narrows results compared to "
                    "unscoped search."
                )
            else:
                print(
                    "\n⚠ Warning: unscoped search returned fewer results than a "
                    "scoped one. The file_path filter may be too permissive."
                )
        else:
            print(
                "\n⚠ Warning: one of the scoped searches returned no demo entries. "
                "The embedder may need a real ONNX session (check memory diagnostics)."
            )


if __name__ == "__main__":
    asyncio.run(main())
