"""
MCP: expose Irvin's tools to Claude, Cursor, or any MCP client.

Prints the handshake and the tool catalog served by the Rust MCP
dispatcher, then shows the client configuration that launches the
server. With --serve it runs the stdio transport instead, which is what
an MCP client spawns. Protocol messages own stdout, so nothing is
printed to it while the transport is running.

Setup:
    irvin init
    pip install "irvin[mcp]"   # required only for --serve

Run:
    python 17_mcp_server_stdio.py [workspace]           # catalog and client config
    python 17_mcp_server_stdio.py [workspace] --serve   # run the stdio server

The server reads .irvin.json and builds its own engine, so it never
shares the session used for the catalog. SSE transport is not implemented.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import shutil
import sys
from pathlib import Path

from irvin import irvin_session


def client_config(config_path: Path) -> str:
    """Build the MCP client entry that launches the Irvin server."""
    command = shutil.which("irvin-mcp") or "irvin-mcp"
    return json.dumps(
        {"mcpServers": {"irvin": {"command": command, "args": [str(config_path)]}}},
        indent=2,
    )


async def main() -> None:
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    serve = "--serve" in sys.argv

    workspace = Path(positional[0] if positional else ".").resolve()
    config_path = workspace / ".irvin.json"
    if not config_path.is_file():
        raise SystemExit(f"No .irvin.json in {workspace}. Run: irvin init")

    has_mcp = importlib.util.find_spec("mcp") is not None

    if serve:
        if not has_mcp:
            raise SystemExit('The stdio transport needs: pip install "irvin[mcp]"')
        # Call the entry point directly. session.mcp.run_stdio() would boot a
        # second engine and re-read .irvin.json from the current directory.
        from irvin.mcp_server import run_stdio_server

        await run_stdio_server(str(config_path))
        return

    async with irvin_session(workspace) as session:
        handshake = await session.mcp.initialize()
        print("Handshake:")
        print(json.dumps(handshake, indent=2))

        # list_tools() returns the raw envelope, not a list of tools.
        catalog = await session.mcp.list_tools()
        tools = catalog.get("tools", []) if isinstance(catalog, dict) else []

        print(f"\nTools ({len(tools)}):")
        for tool in tools:
            description = (tool.get("description") or "").strip().split("\n")[0]
            required = ", ".join(tool.get("inputSchema", {}).get("required", []))
            print(f"  {tool.get('name', '?')}")
            if description:
                print(f"    {description}")
            print(f"    required: {required or 'none'}")

        if tools:
            print("\ncall_tool payload shape:")
            print(json.dumps({"name": tools[0].get("name"), "arguments": {}}, indent=2))
        else:
            print("  The dispatcher returned no tools.")

    print(f"\nMCP package installed: {has_mcp}")
    print("\nAdd this to Claude Desktop or Cursor MCP settings:")
    print(client_config(config_path))


if __name__ == "__main__":
    asyncio.run(main())
