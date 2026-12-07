"""
Budget control: stop a swarm before the invoice grows.

Starts a session with a deliberately tiny spending cap, launches a small
parallel swarm, and shows the engine failing fast when the cap is reached.
The session budget applies across all agent operations; individual agents
can also carry their own budget_usd limits, but this demo leaves them unset
so the session cap is the only gate.

Setup:
    irvin init
    export OPENROUTER_API_KEY=...

Run:
    python 24_budget_controlled_session.py [workspace]

The demo uses a micro-budget to trigger the guard quickly. For production,
use a realistic cap such as 0.50 USD. Non-positive budgets are rejected
before the engine boots.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from irvin import Agent, IrvinBaseError, Provider, Secret, irvin_session
from irvin.agent import AgentMetrics, SwarmRuntimeError, SwarmReport

MODEL = "deepseek/deepseek-chat"
SESSION_BUDGET = 1e-6

GOAL = (
    "Reply with one short sentence about this repository. "
    "Do not create or modify any files."
)


def make_agent(session: Any, name: str, role: str) -> Agent:
    return Agent(
        session=session,
        provider=Provider.OpenRouter,
        api_key=Secret.env("OPENROUTER_API_KEY"),
        model=MODEL,
        role=role,
        name=name,
        temperature=0.0,
        max_tokens=32,
        headers={
            "HTTP-Referer": "https://github.com/intellideep/irvin",
            "X-Title": "Irvin examples",
        },
    )


async def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set; export it first.")

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

    async with irvin_session(workspace, budget_usd=SESSION_BUDGET) as session:
        if not session.swarm.is_available():
            raise SystemExit(
                "Swarm orchestrator is unavailable; "
                "check license, graph, and engine health."
            )

        metrics: dict[str, Any] = session.metrics
        budget = float(metrics.get("budget_usd") or SESSION_BUDGET)
        initial_cost = float(metrics.get("cost_usd") or 0.0)

        print(f"Session budget: ${budget:.8f}")
        print(f"Initial cost:   ${initial_cost:.8f}")

        backend = make_agent(session, "budget-backend", "backend")
        frontend = backend.clone_with(name="budget-frontend", role="frontend")
        team = (backend + frontend).with_strategy("parallel")

        report: SwarmReport | None = None
        outcome: str = "raised"

        try:
            report = await team.run(GOAL)
            outcome = "completed" if report.success else "failed"
        except IrvinBaseError as error:
            print(f"Engine stopped the run: {error}")
        except SwarmRuntimeError as error:
            print(f"Swarm stopped: {error}")

        metrics = session.metrics
        final_cost = float(metrics.get("cost_usd") or 0.0)
        remaining = max(0.0, budget - final_cost)

        print(f"\nFinal session cost: ${final_cost:.8f}")
        print(f"Budget remaining:   ${remaining:.8f}")
        print(f"LLM calls:          {metrics.get('llm_calls', 0)}")

        if report is not None:
            print(f"Swarm outcome: success={report.success}")
            for name, result in report.agents.items():
                files = ", ".join(result.files_changed) or "none"
                print(
                    f"  {name:16} status={result.status:8} "
                    f"cost=${result.cost_usd:.8f} files={files}"
                )

        print("\nPer-agent counters after the stop:")
        for agent in (backend, frontend):
            m: AgentMetrics = agent.metrics()
            print(
                f"  {agent.name:16} runs={m.runs} "
                f"llm_calls={m.llm_calls} cost=${m.cost_usd:.8f}"
            )

        if outcome == "completed":
            raise SystemExit(
                "The swarm completed under the micro-budget. "
                "Lower SESSION_BUDGET or use a paid model to demonstrate the cap."
            )


if __name__ == "__main__":
    asyncio.run(main())
