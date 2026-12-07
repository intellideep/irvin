"""MCP stdio server bridging the Python SDK to the Rust MCP dispatcher.

This module provides the entry point for the ``irvin-mcp`` console script,
which starts a Model Context Protocol server communicating over stdio.
The server exposes Irvin's memory, engram, guardian, and historian
subsystems as tools that external AI assistants can discover and invoke.

The server reads a session configuration file (defaulting to ``.irvin.json``)
to initialize the Irvin engine, then enters the MCP stdio transport loop.
All tool invocations are forwarded to the Rust ``McpServerPy`` dispatcher
which performs the actual subsystem interaction.
"""
from __future__ import annotations

import asyncio
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)

from ._json import safe_json_dict


SERVER_NAME: str = "irvin"
"""Server name advertised during the MCP handshake."""

DEFAULT_CONFIG_FILENAME: str = ".irvin.json"
"""Default session configuration filename searched in the workspace root."""

MAX_TOOL_ARGUMENTS_BYTES: int = 1_048_576
"""Hard cap (1 MiB) on the serialized size of tool argument payloads."""


def _log(level: str, message: str) -> None:
    """Write a structured log line to stderr.

    MCP stdio uses stdout for protocol messages, so all logging must go
    to stderr to avoid corrupting the JSON-RPC stream.
    """
    sys.stderr.write(f"[mcp-server][{level}] {message}\n")
    sys.stderr.flush()


def _safe_json_dumps(value: Any, context: str) -> str:
    """Serialize a value to JSON with descriptive error context."""
    try:
        return json.dumps(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Failed to serialize {context}: {error}. "
            f"Ensure all values are JSON-compatible types."
        ) from error


def _validate_arguments(arguments: Any) -> None:
    """Reject tool argument payloads that exceed the memory cap."""
    if arguments is None:
        return
    serialized = _safe_json_dumps(arguments, "tool arguments")
    size = len(serialized.encode("utf-8"))
    if size > MAX_TOOL_ARGUMENTS_BYTES:
        raise ValueError(
            f"Tool arguments too large: {size} bytes exceeds "
            f"limit of {MAX_TOOL_ARGUMENTS_BYTES} bytes"
        )


def _build_list_tools_handler(mcp_server: Any):
    """Build the ``on_list_tools`` handler for the MCP Server constructor.

    In MCP the handler signature is:
        async (ctx, params: PaginatedRequestParams | None) -> ListToolsResult
    """

    async def handle_list_tools(
        ctx: Any,
        params: PaginatedRequestParams | None,
    ) -> ListToolsResult:
        """Return the catalog of available MCP tools."""
        raw = await mcp_server.list_tools()
        payload = safe_json_dict(raw, context="MCP tool catalog")
        tools_data = payload.get("tools", [])
        tools = [Tool.model_validate(tool) for tool in tools_data]
        return ListToolsResult(tools=tools)

    return handle_list_tools


def _build_call_tool_handler(mcp_server: Any):
    """Build the ``on_call_tool`` handler for the MCP Server constructor.

    In MCP the handler signature is:
        async (ctx, params: CallToolRequestParams) -> CallToolResult
    """

    async def handle_call_tool(
        ctx: Any,
        params: CallToolRequestParams,
    ) -> CallToolResult:
        """Invoke an MCP tool by name with the given arguments."""
        name = params.name
        arguments = params.arguments if params.arguments else {}

        _validate_arguments(arguments)

        call_params = {
            "name": name,
            "arguments": arguments,
        }
        params_json = _safe_json_dumps(
            call_params, f"call_tool({name}) params"
        )

        try:
            raw = await mcp_server.call_tool(params_json)
        except Exception as error:
            error_message = f"Tool '{name}' invocation failed: {error}"
            _log("ERROR", error_message)
            return CallToolResult(
                isError=True,
                content=[TextContent(type="text", text=error_message)],
            )

        return CallToolResult(
            isError=False,
            content=[TextContent(type="text", text=str(raw))],
        )

    return handle_call_tool


async def _serve(engine: Any) -> None:
    """Run the MCP stdio server using the initialized engine.

    Builds the MCP ``Server`` with ``on_list_tools`` and ``on_call_tool``
    handlers passed as constructor keyword arguments, then enters the
    stdio transport loop.
    """
    mcp_server = engine.mcp

    app = Server(
        SERVER_NAME,
        on_list_tools=_build_list_tools_handler(mcp_server),
        on_call_tool=_build_call_tool_handler(mcp_server),
    )

    _log("INFO", "MCP handlers registered, entering stdio transport loop")

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


async def _run(session_json: str) -> None:
    """Initialize the engine from raw session JSON and run the server.

    Used by the ``main()`` CLI entry point. The raw JSON path preserves
    full fidelity with whatever the file contains.
    """
    engine: Optional[Any] = None
    try:
        from .irvin_core import IrvinEnginePy
        engine = await IrvinEnginePy.create(session_json)
        _log("INFO", "Engine initialized, starting MCP server")
        await _serve(engine)
    except asyncio.CancelledError:
        _log("INFO", "Server cancelled by client disconnect")
        raise
    except Exception as error:
        _log("ERROR", f"Server error: {error}")
        _log("DEBUG", traceback.format_exc())
        raise
    finally:
        if engine is not None:
            try:
                await engine.shutdown()
                _log("INFO", "Engine shut down cleanly")
            except Exception as shutdown_error:
                _log(
                    "WARN",
                    f"Error during engine shutdown: {shutdown_error}",
                )


def _load_session_config(config_path: Path) -> str:
    """Load and return the session configuration JSON string."""
    if not config_path.exists():
        raise FileNotFoundError(
            f"Session config file not found: {config_path}"
        )
    if not config_path.is_file():
        raise ValueError(
            f"Session config path is not a regular file: {config_path}"
        )
    return config_path.read_text(encoding="utf-8")


async def run_stdio_server(config_path: Optional[str] = None) -> None:
    """Run the MCP stdio server as a standalone entry point.

    Uses :func:`irvin._engine.create_engine` to initialize the engine,
    which properly processes null values in ``.irvin.json`` and fills
    them with sensible defaults before handing the configuration to the
    Rust runtime.

    Args:
        config_path: Path to the session configuration JSON file.
            When ``None``, defaults to ``.irvin.json`` in the current
            working directory.

    Raises:
        FileNotFoundError: When the configuration file does not exist.
        ValueError: When the configuration path points to a directory.
    """
    if config_path is None:
        config_path = DEFAULT_CONFIG_FILENAME

    config_file = Path(config_path).resolve()

    if not config_file.exists():
        raise FileNotFoundError(
            f"Session config file not found: {config_file}. "
            f"Run 'irvin init' to create a workspace configuration."
        )
    if not config_file.is_file():
        raise ValueError(
            f"Session config path is not a regular file: {config_file}"
        )

    _log("INFO", f"Loading session config from {config_file}")

    from ._engine import create_engine

    engine: Optional[Any] = None
    try:
        engine = await create_engine(workspace_path=str(config_file.parent))
        _log("INFO", "Engine initialized, starting MCP server")
        await _serve(engine)
    except asyncio.CancelledError:
        _log("INFO", "Server cancelled by client disconnect")
        raise
    except Exception as error:
        _log("ERROR", f"Server error: {error}")
        _log("DEBUG", traceback.format_exc())
        raise
    finally:
        if engine is not None:
            try:
                await engine.shutdown()
                _log("INFO", "Engine shut down cleanly")
            except Exception as shutdown_error:
                _log(
                    "WARN",
                    f"Error during engine shutdown: {shutdown_error}",
                )


async def run_sse_server(host: str = "localhost", port: int = 3000) -> None:
    """Run the MCP server over Server-Sent Events transport.

    Placeholder for the HTTP/SSE transport implementation.
    """
    raise NotImplementedError(
        f"SSE transport not yet implemented (host={host!r}, port={port}). "
        "Use run_stdio() for stdio transport, which is the standard "
        "MCP transport for CLI-based AI assistants."
    )


def main(argv: Optional[list[str]] = None) -> None:
    """Entry point for the ``irvin-mcp`` console script."""
    effective_argv = argv if argv is not None else sys.argv[1:]

    if len(effective_argv) > 1:
        sys.stderr.write(
            f"error: expected at most 1 argument (config path), "
            f"got {len(effective_argv)}\n"
        )
        sys.exit(2)

    config_filename = (
        effective_argv[0] if effective_argv else DEFAULT_CONFIG_FILENAME
    )
    config_path = Path(config_filename).resolve()

    _log("INFO", f"Loading session config from {config_path}")

    try:
        session_json = _load_session_config(config_path)
    except FileNotFoundError as error:
        sys.stderr.write(f"error: {error}\n")
        sys.stderr.write(
            "hint: run 'irvin init' to create a workspace configuration\n"
        )
        sys.exit(1)
    except (PermissionError, OSError) as error:
        sys.stderr.write(f"error: failed to read config: {error}\n")
        sys.exit(1)
    except ValueError as error:
        sys.stderr.write(f"error: {error}\n")
        sys.exit(1)

    try:
        asyncio.run(_run(session_json))
    except KeyboardInterrupt:
        _log("INFO", "Interrupted by user")
        sys.exit(130)
    except Exception as error:
        _log("ERROR", f"Fatal error: {error}")
        sys.exit(1)
