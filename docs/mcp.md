# MCP (Model Context Protocol)

MCP is the standard bridge that lets external AI assistants talk to Irvin. It exposes your codebase memory, biological engrams, Guardian safety rules, and Git historian as standard JSON-RPC tools.

You use it to give AI clients like Claude Desktop, Cursor, or Cline direct access to your project's long-term context and safety rails without writing custom plugins.

## Quickstart

Most developers connect Irvin to their AI client by adding it to the client's configuration file. 

### 1. Configure your AI client

Add this block to your `claude_desktop_config.json` (or the equivalent config for Cursor/Cline). Point the `command` to your Irvin CLI or a custom Python script.

```json
{
  "mcpServers": {
    "irvin": {
      "command": "irvin-mcp",
      "args": ["/path/to/your/project/.irvin.json"]
    }
  }
}
```

Restart your AI client. It will automatically spawn the Irvin MCP server over stdio, perform the handshake, and load your tools.

### 2. Test the connection programmatically

If you are building your own AI wrapper in Python, use the SDK to test the handshake and call a tool directly.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # 1. Perform the MCP handshake
        handshake = await session.mcp.initialize()
        print(f"Connected to {handshake.get('serverInfo', {}).get('name')}")

        # 2. See what Irvin exposes
        tools = await session.mcp.list_tools()
        print(f"Available tools: {len(tools)}")

        # 3. Call a specific tool
        result = await session.mcp.call_tool({
            "name": "memory_search",
            "arguments": {
                "query": "database connection preferences",
                "top_k": 3
            }
        })
        
        print(result)

asyncio.run(main())
```

## The Stdio Server

The standard MCP transport is `stdio`. The server reads JSON-RPC messages from standard input and writes responses to standard output. All internal logging is routed to `stderr` so it never corrupts the JSON stream.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # Blocks until the external AI client disconnects
        await session.mcp.run_stdio()

asyncio.run(main())
```

> 🟡 **Warning:** Server-Sent Events (SSE) transport is not yet implemented. Calling `session.mcp.run_sse()` will raise `NotImplementedError`. Stick to `stdio` for all current integrations.

## Exposed Tool Catalog

The MCP server only exposes tools for subsystems that successfully initialized during engine startup. If a subsystem fails to load, its tools are silently omitted from the catalog.

| Subsystem | Exposed Capabilities |
| :--- | :--- |
| **Memory** | Index long-term preferences, search semantic memory. |
| **Engram** | Store biological memories with emotional valence, recall with context. |
| **Guardian** | Validate diffs against safety rules, list active regex/AST patterns. |
| **Historian** | Query Git timeline with natural language, trace symbol evolution. |

## Payload Limits and Error Tolerance

External AI clients sometimes generate malformed JSON or massive payloads. The Python MCP layer is built to tolerate this without crashing your event loop.

### Argument Size Limits

The Rust dispatcher parses arguments into a memory tree. To prevent out-of-memory crashes from runaway AI hallucinations, the server rejects tool arguments that exceed **1 MB** when serialized.

```python
# This will raise ValueError before hitting the Rust layer
huge_payload = {"data": "x" * 2_000_000}
await session.mcp.call_tool({"name": "memory_index", "arguments": huge_payload})
```

### Malformed JSON Tolerance

If the MCP client sends a corrupted handshake or tool response, the SDK wraps the raw string under a `{"value": "..."}` key instead of raising a `JSONDecodeError`. This guarantees your server stays alive to send a proper error message back to the client.

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `FileNotFoundError: Session config file not found` | The `.irvin.json` path passed to the CLI is wrong. | Run `irvin init` in your project root, or pass the correct absolute path. |
| `ValueError: Tool arguments too large` | The AI client sent an argument payload over 1 MB. | Chunk your data or summarize the prompt before sending it to the tool. |
| `NotImplementedError: SSE transport not yet implemented` | You called `run_sse()`. | Use `run_stdio()`, which is the standard transport for CLI-based AI assistants. |
| `ValueError: Failed to serialize call_tool params` | You passed non-JSON types (like sets or custom objects) in `arguments`. | Ensure all values in your `arguments` dictionary are standard JSON types. |

## Full Reference

```python
class McpAPI:
    async def initialize(self) -> dict[str, Any]: ...
    async def list_tools(self) -> list[dict[str, Any]]: ...
    async def call_tool(self, params: dict[str, Any]) -> dict[str, Any]: ...
    async def run_stdio(self) -> None: ...
    async def run_sse(self, host: str = "localhost", port: int = 3000) -> None: ...
```

## Production Checklist

Before deploying Irvin as an MCP server for your team, verify:

* [ ] You pinned the `.irvin.json` config path in your AI client's configuration file.
* [ ] You understand that `stdio` is the only supported transport.
* [ ] You handle `ValueError` for payload sizes if you are building a custom Python wrapper.
* [ ] You verified that the required subsystems (Memory, Guardian, etc.) are actually enabled in your `.irvin.json` so their tools appear in the catalog.
* [ ] You route all custom logging to `stderr` so it never bleeds into the `stdout` JSON-RPC stream.

## What to read next

* [Memory API](memory.md): Understand the semantic search engine that powers the MCP memory tools.
* [Guardian API](guardian.md): Learn how to write the regex and AST rules that the MCP validation tools enforce.
* [Engine](engine.md): Deep dive into how the `.irvin.json` configuration file boots the subsystems that MCP exposes.
