"""
Hello world: one agent, one instruction, real code edits.

Opens an Irvin session, binds a Gemini-backed agent, and sends a single
request. The engine plans the task over the code graph, generates diffs,
validates them through Guardian and the LSP pipeline, and writes the
result to disk. The report includes token usage and the actual cost in USD.

Setup:
    irvin init                 # run once inside your project
    export GEMINI_API_KEY=...  # https://aistudio.google.com/apikey

Run:
    python 01_hello_agent.py [workspace]   # defaults to the current directory

If the engine fails to start, `irvin doctor` reports what is missing.
"""

import asyncio
import os
import sys

from irvin import Agent, Provider, Secret, irvin_session


async def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is not set; export it first.")

    workspace = sys.argv[1] if len(sys.argv) > 1 else "."

    # Boots the engine on entry and shuts it down on exit, even on failure.
    async with irvin_session(workspace) as session:
        agent = Agent(
            session=session,
            provider=Provider.Gemini,
            api_key=Secret.env("GEMINI_API_KEY"),
            model="gemini-3.8-flash",
            role="backend",
            name="fixer",
        )

        result = await agent.run(
            "Add a one-line docstring to every public function that is missing one.",
            timeout_secs=180,
        )

        print(f"Status:          {result.status}")
        print(f"Tasks completed: {result.tasks_completed}")
        print(f"Files changed:   {', '.join(result.files_changed) or 'none'}")
        print(f"Tokens in/out:   {result.tokens_in} / {result.tokens_out}")
        print(f"Cost:            ${result.cost_usd:.4f}")
        print(f"Duration:        {result.duration_secs:.2f}s")

        if result.status != "success":
            print(f"Error:           {result.error or 'unknown'}")
            raise SystemExit(1)

        if result.text:
            print(f"\n{result.text}")


if __name__ == "__main__":
    asyncio.run(main())
