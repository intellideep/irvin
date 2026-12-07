"""MCP (Model Context Protocol) API for tool exposure.

The MCP protocol requires the Python layer to be tolerant to malformed
payloads coming from the Rust FFI. All deserialization goes through
`lenient_json_dict`, which wraps invalid input under a `{"value": ...}`
key instead of raising. This guarantees that a corrupt handshake or
tool response never crashes the event loop.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from ._json import lenient_json_dict

if TYPE_CHECKING:
    from irvin.irvin_core import McpServerPy


class McpAPI:
    """High-level API for Model Context Protocol server operations.

    Wraps the underlying Rust ``McpServerPy`` to provide Pythonic access
    to MCP tool listing, invocation, and server lifecycle management.
    """

    __slots__ = ("_mcp",)

    def __init__(self, mcp_server: "McpServerPy") -> None:
        self._mcp = mcp_server

    async def initialize(self) -> dict[str, Any]:
        """Initialize the MCP server and return its handshake result.

        The returned dictionary contains the protocol version, the
        advertised capabilities, and basic server information. A
        malformed response is wrapped under ``{"value": ...}`` so the
        caller can inspect it without the event loop being interrupted.
        """
        return lenient_json_dict(
            await self._mcp.initialize(), context="mcp initialize"
        )

    async def list_tools(self) -> list[dict[str, Any]]:
        """List the tools exposed by the MCP server.

        Each entry describes one tool with its name, human readable
        description, and JSON input schema. A malformed catalog is
        wrapped under ``{"value": ...}`` so the client can degrade
        gracefully instead of crashing.
        """
        return lenient_json_dict(
            await self._mcp.list_tools(), context="mcp list_tools"
        )

    async def call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        """Invoke an MCP tool by name with the given arguments.

        The ``params`` dictionary must contain the tool name and its
        arguments. The result dictionary carries either the tool output
        or an error description produced by the server. Malformed
        responses are wrapped under ``{"value": ...}`` so the caller
        can surface the raw payload to the end user.
        """
        params_json = json.dumps(params) if params else None
        return lenient_json_dict(
            await self._mcp.call_tool(params_json), context="mcp call_tool"
        )

    async def run_stdio(self) -> None:
        """Run the MCP server over stdio transport.

        Reads JSON-RPC messages from stdin and writes responses to
        stdout. This call blocks until the connection closes.
        """
        from .mcp_server import run_stdio_server

        await run_stdio_server()

    async def run_sse(self, host: str = "localhost", port: int = 3000) -> None:
        """Run the MCP server over Server-Sent Events transport.

        Binds to the given host and port and blocks until the server
        is stopped.
        """
        from .mcp_server import run_sse_server

        await run_sse_server(host, port)
