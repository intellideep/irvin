"""
Historian: ask your Git history a question and read the answer.

Waits for the background indexer, then runs the three query modes: a
natural-language question that returns a generated narrative, a
file-scoped history, and a symbol-scoped history. The file and symbol
are taken from real entries, so the scoped queries always target
something that exists in this repository.

Setup:
    irvin init

Run:
    python 18_historian_narrative.py [workspace] [question]
    python 18_historian_narrative.py . "how did the sandbox evolve?"

No provider key is needed: commits are embedded with the local ONNX
model and the narrative is built from the timeline itself. Indexing
runs in the background with no manual trigger, so a large repository
may need longer than the wait below.
"""

from __future__ import annotations

import asyncio
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from irvin import irvin_session
from irvin.types import HistorianEntry

QUESTION = "how did authentication evolve?"


def show_entries(entries: list[HistorianEntry], title: str) -> None:
    """Print a commit timeline with the symbols each commit touched."""
    print(f"\n{title}")
    if not entries:
        print("  (no entries)")
    for entry in entries:
        when = (
            datetime.fromtimestamp(entry.timestamp).strftime("%Y-%m-%d")
            if entry.timestamp
            else "unknown"
        )
        subject = (entry.message or "").strip().split("\n")[0]
        print(f"  {entry.commit_hash[:8]}  {when}  {entry.author}")
        print(f"    {subject[:70]}")
        if entry.symbols_changed:
            print(f"    symbols: {', '.join(entry.symbols_changed[:5])}")


async def main() -> None:
    args = sys.argv[1:]
    workspace = Path(args[0] if args else ".").resolve()
    question = args[1] if len(args) > 1 else QUESTION

    async with irvin_session(workspace) as session:
        historian = session.historian

        # The indexer runs in the background, so the count is the readiness signal.
        indexed = 0
        for _ in range(20):
            indexed = historian.indexed_commits_count()
            if indexed:
                break
            await asyncio.sleep(0.5)

        print(f"Indexed commits: {indexed}")
        if not indexed:
            raise SystemExit(
                "No commits indexed yet. Run this against a repository with "
                "history, or give the indexer more time."
            )

        result = await historian.query_narrative(question, top_k=10)
        print(f"\nQuestion: {result.query}")
        print(result.narrative.strip() or "(no narrative generated)")
        show_entries(result.entries, f"Commits behind the narrative ({result.count})")

        # Ground the scoped queries in names that really appear in the timeline.
        broad = await historian.query_narrative("recent changes to the codebase", top_k=10)
        files = Counter(f for entry in broad.entries for f in entry.files_changed)
        symbols = Counter(s for entry in broad.entries for s in entry.symbols_changed)

        if files:
            target_file = files.most_common(1)[0][0]
            show_entries(
                await historian.get_file_history(target_file, top_k=5),
                f"File history: {target_file}",
            )

        if symbols:
            target_symbol = symbols.most_common(1)[0][0]
            show_entries(
                await historian.get_symbol_history(target_symbol, top_k=5),
                f"Symbol history: {target_symbol}",
            )

        if not files and not symbols:
            print("\nThe indexed entries carry no file or symbol names.")


if __name__ == "__main__":
    asyncio.run(main())
