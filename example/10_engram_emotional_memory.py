"""
Biological memory: store, fade, and reinforce engrams.

Stores a few memories with emotional valence and importance, recalls them
with and without an emotional context, applies an Ebbinghaus decay sweep,
then reinforces or discards individual memories with feedback. Recall
reports both active and blocked memories, so fading is observable rather
than assumed.

Setup:
    irvin init

Run:
    python 10_engram_emotional_memory.py [workspace]

No LLM is involved, so no provider key is needed. apply_decay is a global
sweep over unconsolidated episodic engrams: use a scratch workspace if the
store already holds real memories. Consolidation (episodic to semantic)
lives on Agent.consolidate() and is scoped to that agent.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from irvin import irvin_session
from irvin.engram import FeedbackType, RecallResult

TAG = "engram-demo"
QUERY = "user preferences, project setup, and past mistakes"

MEMORIES = {
    "type-hints": ("The user wants explicit type hints on public functions.", 0.8, 0.9),
    "short-summary": ("The user liked the short summary format.", 0.6, 0.3),
    "slow-tests": ("Running the full test suite unasked wasted twenty minutes.", -0.7, 0.85),
    "typo": ("A typo in a variable name annoyed the user.", -0.4, 0.25),
    "sqlite": ("The project stores local state in SQLite.", 0.0, 0.5),
}


def show(result: RecallResult, title: str) -> None:
    """Print the demo engrams from a recall result, active and blocked."""
    print(f"\n{title}")
    for label, memories in (
        ("active", result.active_memories),
        ("blocked", result.blocked_memories),
    ):
        mine = [m for m in memories if TAG in m.metadata.tags]
        if not mine:
            print(f"  {label:7} none")
        for m in mine:
            print(
                f"  {label:7} valence={m.emotional.valence:+.2f} "
                f"importance={m.biological.importance:.2f} "
                f"decay={m.biological.decay_rate:.2f}  {m.content[:50]}"
            )


async def main() -> None:
    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

    async with irvin_session(workspace) as session:
        engram = session.engram
        ids: dict[str, str] = {}

        for name, (content, valence, importance) in MEMORIES.items():
            ids[name] = await engram.store(
                content, valence=valence, importance=importance, tags=[TAG]
            )
            print(f"stored {name:14} {ids[name][:8]}")

        show(await engram.recall(QUERY, top_k=20), "Baseline recall")

        # Mood-congruent recall: the current emotional state biases what surfaces.
        show(
            await engram.recall(QUERY, top_k=20, emotional_context=-0.7),
            "Recall with a negative emotional context",
        )

        # The factor is retention: 0.0 fades fastest, 1.0 preserves everything.
        affected = await engram.apply_decay(0.35)
        print(f"\nDecay sweep affected {affected} engram(s).")
        show(await engram.recall(QUERY, top_k=20), "After decay")

        await engram.apply_feedback(ids["type-hints"], FeedbackType.POSITIVE)
        await engram.apply_feedback(ids["slow-tests"], FeedbackType.REMEMBER)
        await engram.apply_feedback(ids["typo"], FeedbackType.FORGET)
        print("\nApplied positive, remember, and forget feedback.")
        show(await engram.recall(QUERY, top_k=20), "After feedback")

        # There is no delete call. Forget marks an engram for later pruning,
        # so the demo does not leave strong memories behind.
        for engram_id in ids.values():
            await engram.apply_feedback(engram_id, FeedbackType.FORGET)
        print(f"\nMarked {len(ids)} demo engram(s) for pruning.")


if __name__ == "__main__":
    asyncio.run(main())
