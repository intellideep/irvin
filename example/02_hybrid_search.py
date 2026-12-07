"""
Hybrid search.

Walks through three search strategies on the same codebase:

1. BM25 (alpha=0.0) — classic keyword matching, like grep.
2. Vector (alpha=1.0) — pure semantic similarity, ignores exact words.
3. Hybrid + graph (alpha=0.5, depth=2) — combines both signals and
   expands results through the code graph to surface related symbols.

The second query demonstrates why hybrid search matters: asking for
"secure command execution" should surface `SandboxAPI`, `seccomp`,
and `landlock` even though none of those words appear in the query.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from irvin import irvin_session


async def ensure_index(session) -> None:
    """Build the code graph and search index if they are empty."""

    # Step 1 — populate the code graph from source files on disk.
    graph_stats = session.graph.stats()
    node_count = graph_stats.nodes

    if node_count == 0:
        print("  Indexing repository into the code graph...")
        indexed_files = await session.graph.index_repository()
        print(f"     {indexed_files} files indexed")
    else:
        print(f"  Code graph ready — {node_count} nodes")

    # Step 2 — build the search index (BM25 + embeddings) from the graph.
    chunk_count = session.search.indexed_chunks_count()

    if chunk_count == 0:
        print("  Building search index from code graph...")
        stats = await session.search.rebuild_index()
        print(
            f"     {stats.chunks_indexed} chunks from "
            f"{stats.files_indexed} files in {stats.build_time_ms} ms"
        )
    else:
        print(f"  Search index ready — {chunk_count} chunks")

def print_results(results, title: str, *, limit: int = 5) -> None:
    """Pretty-print a list of search results."""

    separator = "─" * 72
    print(f"\n{separator}")
    print(f"  {title}")
    print(separator)

    if not results:
        print("  (no results)")
        return

    for rank, hit in enumerate(results[:limit], start=1):
        chunk = hit.chunk
        symbol_suffix = f" → {chunk.symbol}" if chunk.symbol else ""
        location = f"{chunk.file_path}:{chunk.start_line}-{chunk.end_line}{symbol_suffix}"

        print(f"\n  [{rank}]  {location}")
        print(f"       score    {hit.score:6.4f}   bm25 {hit.bm25_score:.4f}   vector {hit.vector_score:.4f}")

        # Show a short, readable preview of the surrounding context.
        body = hit.formatted_context or chunk.content
        preview = body[:200].replace("\n", " ⏎ ").strip()
        if len(body) > 200:
            preview += "…"
        print(f"       preview  {preview}")


async def run_keyword_query(session) -> None:
    """Show how the three strategies behave on a literal keyword."""

    query = "sandbox"
    print(f"\nQuery: {query!r}")

    bm25_hits = await session.search.hybrid_search(
        query=query, top_k=5, alpha=0.0, depth=0,
    )
    print_results(bm25_hits, "Pure BM25 (alpha=0.0) — grep-like keyword match")

    vector_hits = await session.search.hybrid_search(
        query=query, top_k=5, alpha=1.0, depth=0,
    )
    print_results(vector_hits, "Pure vector (alpha=1.0) — meaning-based match")

    hybrid_hits = await session.search.hybrid_search(
        query=query, top_k=5, alpha=0.5, depth=2,
    )
    print_results(hybrid_hits, "Hybrid + graph (alpha=0.5, depth=2)")


async def run_semantic_query(session) -> None:
    """Show that embeddings find related code without matching words."""

    query = "secure command execution"
    print(f"\n  Query: {query!r}")
    print("   BM25 alone would miss 'sandbox', 'seccomp', and 'landlock'.")
    print("   Embeddings capture the concept even without word overlap.")

    hits = await session.search.hybrid_search(
        query=query, top_k=5, alpha=0.7, depth=2,
    )
    print_results(hits, "Semantic search (alpha=0.7, depth=2)")



async def main() -> None:
    workspace = Path("./my-project")

    async with irvin_session(workspace=workspace) as session:
        await ensure_index(session)
        await run_keyword_query(session)
        await run_semantic_query(session)


if __name__ == "__main__":
    asyncio.run(main())