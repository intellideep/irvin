"""
Navigate your codebase as a graph.

This tutorial script shows how to explore your code structure using Irvin
Code Graph. The graph treats your code as a directed network where nodes
are entities like files, classes, and functions, while edges represent
relationships such as containment, function calls, and imports.

The exploration happens in four phases. First, we index the workspace by
parsing files with tree-sitter. Then we run a diagnostic to find which
symbols are actually indexed, using hybrid search as a fallback. Next, we
analyze dependencies starting from a seed symbol, expanding outward to find
direct neighbors and the broader blast radius of potential changes. Finally,
we compute global complexity metrics.

Usage:
    python 03_code_graph_explorer.py              # Auto-selects a seed
    python 03_code_graph_explorer.py SandboxAPI   # Specific seed
"""

import asyncio
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from irvin import irvin_session


# Display icons mapped to different entity types in the graph.
ENTITY_ICONS = {
    "file": "📄",
    "class": "🏛️",
    "function": "⚙️",
    "import": "📥",
    "external": "🌐",
}

# Readable labels for the different kinds of relationships between nodes.
EDGE_LABELS = {
    "contains": "→ contains",
    "calls": "⇢ calls",
    "imports": "⤓ imports",
    "inherits": "⤴ inherits from",
}


#  PHASE 1: INDEXING THE CODEBASE
async def ensure_graph_populated(session) -> None:
    """
    Makes sure the code graph is populated before we run any queries.
    """
    print("\n" + "=" * 72)
    print("  PHASE 1: Indexing the codebase")
    print("=" * 72)

    graph_stats = session.graph.stats()
    node_count = graph_stats.nodes

    if node_count > 0:
        print(f"\n  ✅  Code Graph is already indexed")
        print(f"      Nodes: {node_count}")
        print(f"      Edges: {graph_stats.edges}")
        return

    print("\n  📂  Code Graph is empty — indexing repository...")
    print("      Parsing files with tree-sitter (Python, Rust, JS, TS, Java, Go)")

    indexed = await session.graph.index_repository()

    print(f"\n  ✅  Indexing complete")
    print(f"      Files parsed: {indexed}")

    graph_stats = session.graph.stats()
    print(f"      Nodes extracted: {graph_stats.nodes}")
    print(f"      Edges created: {graph_stats.edges}")


#  PHASE 2: DIAGNOSING AVAILABLE SYMBOLS
async def diagnose_available_names(session) -> list[str]:
    """
    Figures out which symbols are actually indexed in the graph.
    The structural name index might not be fully populated right after
    indexing, especially for symbols with special formats. We solve this
    by using the hybrid search index as a fallback. The search index
    extracts symbol names directly from the content chunks rather than
    relying on the structural index. Returns a list of discovered symbols.
    """
    print("\n" + "=" * 72)
    print("  PHASE 2: Diagnosing available symbols")
    print("=" * 72)
    print("\n  🔍  Searching for indexed symbols...")

    found_names: list[str] = []

    # A list of common symbols we use as probes to test the search index.
    probe_queries = [
        "SandboxAPI", "Agent", "Memory", "Search", "Graph",
        "Lsp", "Guardian", "Session", "Provider", "Secret",
        "Tool", "Loop", "Swarm", "Config", "Error",
    ]

    for q in probe_queries:
        try:
            results = await session.graph.search(query=q, top_k=3)
            for loc in results:
                if loc.symbol and loc.symbol not in found_names:
                    if not loc.symbol.startswith('.'):
                        found_names.append(loc.symbol)
        except Exception:
            pass

    if found_names:
        print(f"\n  ✅  Found {len(found_names)} symbols")
        print("      First 15:")
        for name in found_names[:15]:
            print(f"        • {name}")
    else:
        print("\n  ⚠️   No symbols found")
        print("      The name index might be incomplete")

    return found_names


#  PHASE 3: DEPENDENCY ANALYSIS
async def find_seed_via_search(session, seed: str) -> list[dict]:
    """
    Looks up a symbol using the search index when the strict typed query fails.
    This acts as a fallback when the structural name index is missing the symbol
    but the text search can still locate it inside the chunk contents.
    """
    results = await session.graph.search(query=seed, top_k=5)
    if not results:
        return []

    locations = []
    for loc in results:
        locations.append({
            "file_path": loc.file_path,
            "line": loc.line,
            "column": loc.column,
            "symbol": loc.symbol,
            "source": loc.source,
        })
    return locations


def render_search_results(results: list[dict], title: str) -> None:
    """Prints search results in a clean tabular layout."""
    separator = "─" * 72
    print(f"\n{separator}")
    print(f"  {title}  — {len(results)} results")
    print(separator)

    if not results:
        print("  (no results)")
        return

    for i, r in enumerate(results, 1):
        symbol = r.get("symbol", "unknown")
        file_path = r.get("file_path", "unknown")
        line = r.get("line", 0)
        source = r.get("source", "unknown")
        print(f"  [{i}] {symbol}")
        print(f"      Location: {file_path}:{line}")
        print(f"      Source: {source}")


async def analyze_dependencies(session, seed: str, depth: int) -> dict:
    """
    Walks the dependency graph outward from a seed symbol up to a given depth.
    We run a breadth-first expansion and gather detailed statistics about
    the discovered nodes, including entity types, relationship types, and
    affected files. A depth of one gives direct neighbors like callers and
    imports, while a depth of two reveals the full blast radius of a change.
    """
    nodes = await session.graph.query(seeds=[seed], depth=depth)

    if not nodes:
        return {
            "nodes": [],
            "node_count": 0,
            "by_entity": {},
            "by_file": {},
        }

    by_entity = Counter(n.entity_type for n in nodes)
    by_file = Counter(n.file_path for n in nodes)

    return {
        "nodes": nodes,
        "node_count": len(nodes),
        "by_entity": dict(by_entity),
        "by_file": dict(by_file),
    }


async def render_graph_subgraph(session, seed: str, depth: int, title: str) -> int:
    """
    Renders a subgraph centered around a specific seed symbol.
    It tries a strict typed query first, then falls back to a text search
    if the exact name match fails. Returns the total number of nodes found.
    """
    separator = "─" * 72
    print(f"\n{separator}")
    print(f"  {title}")
    print(separator)

    # Try the typed query first since it uses the faster structural index.
    analysis = await analyze_dependencies(session, seed, depth)
    nodes = analysis["nodes"]

    if not nodes:
        print(f"\n  ⚠️   Typed query returned 0 nodes for '{seed}'")
        print(f"  💡  Falling back to content search...")

        search_results = await find_seed_via_search(session, seed)
        if search_results:
            render_search_results(search_results, f"Search results for '{seed}'")
            return len(search_results)
        else:
            print(f"  ❌  No results found")
            return 0

    # Print the overall statistics for this subgraph.
    print(f"\n  📊  Subgraph statistics:")
    print(f"      Total nodes: {analysis['node_count']}")
    print(f"      Affected files: {len(analysis['by_file'])}")

    print(f"\n  📋  Entity type distribution:")
    for entity, count in sorted(analysis['by_entity'].items(), key=lambda x: -x[1]):
        icon = ENTITY_ICONS.get(entity, "•")
        print(f"      {icon}  {entity:<12s}  {count:>4d}")

    # Group and render the nodes by their source file.
    print(f"\n  📁  Nodes by file:")
    by_file = defaultdict(list)
    for node in nodes:
        by_file[node.file_path].append(node)

    for file_path in sorted(by_file.keys()):
        file_nodes = sorted(
            by_file[file_path],
            key=lambda n: (n.line_start or 0, n.entity_type),
        )
        print(f"\n    📄  {file_path}")
        for node in file_nodes:
            icon = ENTITY_ICONS.get(node.entity_type, "•")
            loc = f"L{node.line_start}" if node.line_start else ""
            sig_preview = (node.signature[:50] + "…") if len(node.signature) > 50 else node.signature
            print(f"       {icon}  {node.entity_type:<8s} {node.name:<35s} {loc:<6s}")
            if sig_preview:
                print(f"          {sig_preview}")

    return len(nodes)


#  PHASE 4: GLOBAL STATISTICS
async def print_global_stats(session, available_names: list[str]) -> None:
    """
    Prints a high-level overview of the entire code graph.
    Uses stats() for global node/edge counts and aggregates entity types
    across discovered symbols via graph queries.
    """
    separator = "─" * 72
    print(f"\n{separator}")
    print("  PHASE 4: Global Code Graph statistics")
    print(separator)

    stats = session.graph.stats()
    print(stats)

    print(f"\n  📊  General metrics:")
    print(f"      Total nodes: {stats.nodes}")
    print(f"      Total edges: {stats.edges}")
    print(f"      Average degree: {stats.average_degree:.2f}")

    if stats.average_degree > 5:
        print(f"      ⚠️   High structural coupling")
    elif stats.average_degree < 2:
        print(f"      ✅  Low coupling (good modular design)")

    if available_names:
        nodes = await session.graph.query(seeds=available_names, depth=2)
        unique_nodes = {n.id: n for n in nodes}.values()
        by_entity = Counter(n.entity_type for n in unique_nodes)

        if by_entity:
            total_sampled = sum(by_entity.values())
            print(f"\n  📋  Entity type distribution (across {total_sampled} reachable nodes):")
            for entity, count in sorted(by_entity.items(), key=lambda kv: -kv[1]):
                icon = ENTITY_ICONS.get(entity, "•")
                percentage = (count / total_sampled * 100) if total_sampled > 0 else 0
                print(f"      {icon}  {entity:<12s}  {count:>6d}  ({percentage:5.1f}%)")

#  MAIN
async def main() -> None:
    """
    The main entry point for the graph explorer tutorial.
    It walks through indexing the codebase, diagnosing available symbols,
    picking a seed, analyzing direct and transitive dependencies, and
    finally printing global metrics. It also suggests new seeds to try.
    """
    print("\n  This script analyzes your code structure as a directed graph.")
    print("  Discover dependencies, blast radius, and structural complexity.")

    workspace = Path("./my-project")
    seed_arg = sys.argv[1] if len(sys.argv) > 1 else None

    async with irvin_session(workspace=workspace) as session:
        # Indexing
        await ensure_graph_populated(session)

        # Phase 2: Symbol diagnosis
        available_names = await diagnose_available_names(session)

        # Picking a seed
        print("\n" + "=" * 72)
        print("  PHASE 3: Dependency analysis")
        print("=" * 72)

        if seed_arg:
            seed = seed_arg
            print(f"\n  🎯  Seed specified via CLI: '{seed}'")
        elif available_names:
            seed = available_names[0]
            print(f"\n  🎯  Auto-selected seed: '{seed}'")
            print(f"      (first symbol found during diagnosis)")
        else:
            seed = "SandboxAPI"
            print(f"\n  🎯  Default seed: '{seed}'")
            print(f"      (fallback when no diagnosis is available)")

        # Direct dependencies
        print("\n" + "─" * 72)
        print("  📍  Direct dependency analysis (depth=1)")
        print("─" * 72)
        print("\n  This analysis shows the immediate neighbors of the seed:")
        print("  • Functions or classes the seed calls or uses")
        print("  • Functions or classes that call the seed")
        print("  • Direct imports and dependencies")

        count_depth1 = await render_graph_subgraph(
            session, seed, depth=1,
            title=f"Direct dependencies of '{seed}'"
        )

        # Blast radius
        if count_depth1 > 0:
            print("\n" + "─" * 72)
            print("  💥  Blast radius analysis (depth=2)")
            print("─" * 72)
            print("\n  This analysis shows the impact of changing the seed:")
            print("  • Everything that breaks if you change the seed signature")
            print("  • Transitive dependencies (callers of callers)")
            print("  • Useful for assessing refactoring risk")

            await render_graph_subgraph(
                session, seed, depth=2,
                title=f"Blast radius of '{seed}'"
            )

        # Global stats
        await print_global_stats(session, available_names)

        print("\n" + "=" * 72)
        print("  💡  Next steps")
        print("=" * 72)
        print("\n  Try these symbols as seeds:")
        print("  python 03_code_graph_explorer.py <ClassName>")

        if available_names:
            print("\n  Available symbols:")
            for name in available_names[:10]:
                print(f"    • {name}")

        print("  ✅  Analysis complete")


if __name__ == "__main__":
    asyncio.run(main())
