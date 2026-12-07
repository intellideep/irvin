"""
Skill synthesis: turn repeated successes into a reusable pattern.

Records several similar successful interactions with skills.synthesize().
The synthesizer keeps a sliding window of recent successes and distills a
pattern once three or more consecutive entries share a similar embedding.

Setup:
    irvin init
    irvin license activate <key>   # synthesis requires an active Pro license

Run:
    python 11_skill_synthesis.py [workspace]

No LLM is called: synthesize() takes a prompt and a summary of what worked.
There is no delete API for skills, and persistence depends on the configured
storage backend, so prefer a scratch workspace.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from irvin import irvin_session

MODULES = ["billing.py", "invoices.py", "receipts.py"]
SUCCESSES = [
    (
        f"Add missing docstrings to the public functions in {module}",
        f"Found the public functions without docstrings in {module}, added a "
        "one-line summary to each, and left signatures and behavior unchanged.",
    )
    for module in MODULES
]

MATCHING_QUERY = "document public functions that have no docstring"
UNRELATED_QUERY = "configure a Kubernetes ingress with TLS"

POLL_INTERVAL_SECS = 0.5
POLL_MAX_ATTEMPTS = 10


def show(matches: list[dict], title: str) -> None:
    """Print recalled skill patterns with provenance and relevance."""
    print(f"\n{title}")
    print("-" * 72)
    if not matches:
        print("  (no patterns above the relevance threshold)")
        return
    for i, match in enumerate(matches, start=1):
        skill_id = match["skill_id"]
        relevance = match["relevance"]
        source = match["source"]
        content = match["content"]
        print(f"  [{i}] {skill_id[:12]}  relevance={relevance:.3f}  source={source}")
        preview = content[:120].replace("\n", " ")
        if len(content) > 120:
            preview += "..."
        print(f"      {preview}")


async def wait_for_distillation(
    skill_count, before: int, *, interval: float, max_attempts: int
) -> int:
    """
    Distillation runs inside after the sliding window fills
    with similar successes. The count may lag the synthesize() calls by a
    few hundred milliseconds, so we poll with a bounded retry loop rather
    than a blind sleep.
    """
    for attempt in range(1, max_attempts + 1):
        current = skill_count()
        if current > before:
            print(f"  Distillation detected on poll #{attempt} ({current} skills)")
            return current
        await asyncio.sleep(interval)
    return skill_count()


async def main() -> None:
    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    print(f"Workspace: {workspace}")

    async with irvin_session(workspace) as session:
        skills = session.skills

        if not skills.is_available():
            raise SystemExit(
                "Skill synthesizer unavailable: it needs an active Pro license "
                "and a loaded embedder."
            )

        before = skills.skill_count()
        print(f"\nSkills in index before: {before}")

        # Record successes
        print(f"\nRecording {len(SUCCESSES)} similar successes into the sliding window:")
        for i, (prompt, summary) in enumerate(SUCCESSES, start=1):
            accepted = await skills.synthesize(prompt, summary)
            status = "accepted" if accepted else "rejected"
            print(f"  {i}/{len(SUCCESSES)}  [{status}]  {prompt}")

        # Wait for distillation: poll the sync skill_count()
        print(f"\nPolling for distillation (interval={POLL_INTERVAL_SECS}s, "
              f"max={POLL_MAX_ATTEMPTS} attempts)...")
        started = time.monotonic()
        after = await wait_for_distillation(
            skills.skill_count,
            before,
            interval=POLL_INTERVAL_SECS,
            max_attempts=POLL_MAX_ATTEMPTS,
        )
        elapsed = time.monotonic() - started

        new_patterns = after - before
        print(f"\nSkills in index after:  {after}  (new: {new_patterns}, "
              f"elapsed: {elapsed:.2f}s)")
        if new_patterns == 0:
            print(
                "No new pattern was distilled. Possible causes:\n"
                "  - The sliding window already held dissimilar successes.\n"
                "  - These entries reinforced an existing pattern instead of\n"
                "    creating a new one (deduplication threshold >= 0.92).\n"
                "  - The Pro license is inactive (synthesize becomes a no-op)."
            )

        #Recall: similarity-based ranking
        matching = await skills.recall(MATCHING_QUERY, top_k=3)
        show(matching, f"Recall (matching): {MATCHING_QUERY!r}")

        unrelated = await skills.recall(UNRELATED_QUERY, top_k=3)
        show(unrelated, f"Recall (unrelated): {UNRELATED_QUERY!r}")

        # Sanity check
        if new_patterns > 0 and matching and unrelated:
            top_matching = matching[0]["relevance"]
            top_unrelated = unrelated[0]["relevance"]
            if top_matching > top_unrelated:
                print(
                    f"\nRanking is correct: matching query scored "
                    f"{top_matching:.3f} vs unrelated {top_unrelated:.3f}."
                )
            else:
                print(
                    f"\nWarning: unrelated query scored higher "
                    f"({top_unrelated:.3f} > {top_matching:.3f}). "
                    f"The embedding space may need more examples."
                )


if __name__ == "__main__":
    asyncio.run(main())
