# MCP Server

The standalone MCP server bridges Irvin and external AI assistants over standard input and output. It boots the engine, exposes your memory, engrams, Guardian rules, and historian as JSON-RPC tools, and blocks until the client disconnects.

You use this module when you need to run Irvin as a dedicated background process for tools like Claude Desktop, Cursor, or Cline.

## Quickstart

Initialize your workspace and start the server.

### 1. Initialize the workspace

```bash
irvin init
```

This creates the `.irvin.json` configuration file the server needs to boot.

### 2. Run the server via CLI

```bash
irvin-mcp
```

The server reads `.irvin.json` from your current directory, starts the engine, and waits for JSON-RPC messages on standard input.

### 3. Run the server programmatically

If you are embedding the server in your own Python application, call the async entry point directly.

```python
import asyncio
from irvin.mcp_server import run_stdio_server

async def main():
    await run_stdio_server(config_path=".irvin.json")

asyncio.run(main())
```

## Configuration

The server requires a session configuration file to initialize the engine. By default, it looks for `.irvin.json` in the current working directory.

Pass a custom path to the CLI or the Python function to override this.

```bash
irvin-mcp /opt/projects/backend/.irvin.json
```

If the file does not exist, the server exits immediately with a `FileNotFoundError` and prints a hint to run `irvin init`.

## Programmatic API

Use `run_stdio_server` to start the transport loop from Python.

```python
await run_stdio_server(config_path="/path/to/.irvin.json")
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `config_path` | `str` or `None` | No | `None` | Path to the session configuration JSON file. Resolves relative to the current working directory when omitted. |

This function blocks the event loop until the client closes the connection. It guarantees the engine shuts down cleanly even if an exception occurs during serving.

## Tool Argument Limits

External AI clients sometimes generate massive payloads. The Rust dispatcher parses tool arguments into a memory tree. To prevent out-of-memory crashes from runaway AI hallucinations, the server enforces a hard limit.

Tool arguments cannot exceed 1 MB (1,048,576 bytes) when serialized to JSON.

```python
# Raises ValueError before hitting the Rust layer
huge_payload = {"data": "x" * 2_000_000}
```

If a client sends a payload larger than this limit, the server rejects the call and returns a structured JSON-RPC error to the client without crashing the process.

## Logging and Standard I/O

The MCP stdio transport uses standard output exclusively for JSON-RPC protocol messages. 

All internal logging, warnings, and errors route to standard error. This guarantees that debug logs never corrupt the JSON stream or break the client parser.

```python
# This is safe. It writes to stderr.
sys.stderr.write("[mcp-server][INFO] Engine initialized\n")
```

Never use `print()` or write to `sys.stdout` inside custom tool handlers.

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `FileNotFoundError: Session config file not found` | The `.irvin.json` path is wrong or missing. | Run `irvin init` in your project root, or pass the correct absolute path. |
| `ValueError: Tool arguments too large` | The AI client sent an argument payload over 1 MB. | Chunk your data or summarize the prompt before sending it to the tool. |
| `NotImplementedError: SSE transport not yet implemented` | You called `run_sse_server()`. | Use `run_stdio_server()`, which is the standard transport for CLI-based AI assistants. |
| `ValueError: Failed to serialize call_tool params` | You passed non-JSON types in the arguments dictionary. | Ensure all values are standard JSON types like strings, numbers, lists, or dicts. |

## Full Reference

```python
async def run_stdio_server(config_path: Optional[str] = None) -> None: ...
async def run_sse_server(host: str = "localhost", port: int = 3000) -> None: ...
def main(argv: Optional[list[str]] = None) -> None: ...
```

## Production Checklist

Before deploying the standalone MCP server for your team, verify these items:

* [ ] You pinned the `.irvin.json` config path in your AI client configuration file.
* [ ] You understand that stdio is the only supported transport.
* [ ] You route all custom logging to standard error so it never bleeds into the standard output JSON-RPC stream.
* [ ] You handle `ValueError` for payload sizes if you are building a custom Python wrapper.
* [ ] You verified that the required subsystems are actually enabled in your `.irvin.json` so their tools appear in the catalog.

## What to read next

* [MCP API](mcp.md): Interact with the MCP server programmatically from within a Python session.
* [Engine](engine.md): Deep dive into how the `.irvin.json` configuration file boots the subsystems that the server exposes.
* [Guardian API](guardian.md): Learn how to write the regex and AST rules that the MCP validation tools enforce.
