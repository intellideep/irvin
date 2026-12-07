"""
Learning team: record lessons, consolidate them, recall them later.

Creates three agents with shared engrams and consolidation enabled. Each
agent records a lesson from its work, then runs an explicit consolidation
cycle. The session is closed and reopened to show whether the lessons
remain available to the team. The example does not call agent.run(), so
no LLM tokens are spent; consolidate_on_finish is configured for real
workflows, while consolidate() is called directly to keep the demo
deterministic.

Setup:
    irvin init
    export OPENROUTER_API_KEY=...

Run:
    python 23_learning_team.py [workspace]

Persistence depends on the engine storage backend. With a purely
in-memory backend, the second session will not see the first. There is
no delete API for engrams, so prefer a scratch workspace.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from irvin import Agent, IrvinBaseError, Provider, Secret, irvin_session

MODEL = "deepseek/deepseek-chat"
TEAM_TAG = "learning-team-demo"
QUERY = "What should the team do when a change fails verification?"

LESSONS: list[dict[str, Any]] = [
    {
        "role": "backend",
        "name": "backend",
        "content": (
            "When a backend change fails verification, rerun the verify "
            "command and fix the implementation before requesting review."
        ),
        "valence": 0.6,
        "importance": 0.85,
    },
    {
        "role": "frontend",
        "name": "frontend",
        "content": (
            "When a frontend change fails verification, reproduce the "
            "failing interaction locally and keep the component API stable."
        ),
        "valence": 0.5,
        "importance": 0.75,
    },
    {
        "role": "reviewer",
        "name": "reviewer",
        "content": (
            "If a change makes tests pass by editing the tests, reject it "
            "and fix the implementation instead."
        ),
        "valence": -0.6,
        "importance": 0.9,
    },
]


def make_agent(session: Any, role: str, name: str) -> Agent:
    return Agent(
        session=session,
        provider=Provider.OpenRouter,
        api_key=Secret.env("OPENROUTER_API_KEY"),
        model=MODEL,
        role=role,
        name=name,
        share_memory=True,
        share_engrams=True,
        share_skills=True,
        consolidate_on_finish=True,
        headers={
            "HTTP-Referer": "https://github.com/intellideep/irvin",
            "X-Title": "Irvin examples",
        },
    )


def extract_memories(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("active_memories", "active", "memories", "results", "entries"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def memory_tags(memory: dict[str, Any]) -> list[str]:
    tags = memory.get("tags")
    if isinstance(tags, list):
        return [str(tag) for tag in tags]
    metadata = memory.get("metadata")
    if isinstance(metadata, dict):
        nested_tags = metadata.get("tags")
        if isinstance(nested_tags, list):
            return [str(tag) for tag in nested_tags]
    return []


def memory_content(memory: dict[str, Any]) -> str:
    return str(memory.get("content", ""))


async def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set; export it first.")

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

    print("Session 1: recording and consolidating")
    async with irvin_session(workspace) as session:
        agents = [
            make_agent(session, lesson["role"], lesson["name"])
            for lesson in LESSONS
        ]
        first = agents[0]
        print(
            f"Team config: consolidate_on_finish={first.consolidate_on_finish} "
            f"share_engrams={first.share_engrams}"
        )

        for agent, lesson in zip(agents, LESSONS):
            engram = await agent.engram()
            engram_id = await engram.store(
                lesson["content"],
                valence=lesson["valence"],
                importance=lesson["importance"],
                tags=[TEAM_TAG, agent.name],
            )
            print(f"  {agent.name}: stored {engram_id[:8]}")

        for agent in agents:
            try:
                report = await agent.consolidate()
            except IrvinBaseError as error:
                raise SystemExit(
                    f"Consolidation failed for {agent.name}: {error}"
                )
            print(
                f"  {agent.name}: consolidated "
                f"episodic={report.get('episodic_processed', 0)} "
                f"semantic={report.get('semantic_created', 0)} "
                f"decayed={report.get('decayed', 0)} "
                f"pruned={report.get('pruned', 0)}"
            )

    print("\nSession 2: fresh engine, same team")
    async with irvin_session(workspace) as session:
        agents = [
            make_agent(session, lesson["role"], lesson["name"])
            for lesson in LESSONS
        ]
        recalled_by_agent: dict[str, list[dict[str, Any]]] = {}
        total = 0

        for agent in agents:
            engram = await agent.engram()
            payload = await engram.recall(QUERY, top_k=10)
            memories = [
                memory
                for memory in extract_memories(payload)
                if TEAM_TAG in memory_tags(memory)
            ]
            recalled_by_agent[agent.name] = memories
            total += len(memories)

            print(f"  {agent.name}: recalled {len(memories)} team lesson(s)")
            for memory in memories[:2]:
                print(f"    - {memory_content(memory)[:90]}")

        if total == 0:
            raise SystemExit(
                "No lessons persisted into the second session. "
                "The active storage backend may be in-memory."
            )

        reviewer_memories = recalled_by_agent.get("reviewer", [])
        shared = [
            memory
            for memory in reviewer_memories
            if any(tag in ("backend", "frontend") for tag in memory_tags(memory))
        ]

        if shared:
            print(
                "\nShared engrams confirmed: reviewer recalled "
                "lessons from other agents."
            )
        else:
            print(
                "\nWarning: reviewer did not recall lessons from other agents; "
                "engram sharing may be agent-scoped in this build."
            )


if __name__ == "__main__":
    asyncio.run(main())
