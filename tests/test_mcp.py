"""Production-grade tests for the irvin.mcp module.

Two independent surfaces are verified:

1. ``lenient_json_dict`` (the deserializer used by ``McpAPI``) never
   raises and always returns a dict, wrapping invalid input under a
   ``value`` key. This is tested directly against the function
   exported by ``irvin._json``.

2. ``McpAPI`` is tested through its public async methods only. The
   tests mock the underlying ``McpServerPy`` FFI and assert on the
   dictionaries returned by ``initialize``, ``list_tools``, and
   ``call_tool``. Internal helpers are never imported.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest

from irvin._json import lenient_json_dict
from irvin.mcp import McpAPI


class TestLenientJsonDictContract:
    """Verify the exact contract ``McpAPI`` depends on.

    ``McpAPI`` requires that NO malformed FFI payload can crash the
    Python event loop. Every input — dict, string, list, primitive,
    or garbage — must degrade to a dict with at least a ``value`` key.
    """

    def test_dict_passthrough_is_identity(self):
        """A pre-parsed dict from the FFI is returned by reference."""
        payload = {"protocolVersion": "2024-11-05"}
        assert lenient_json_dict(payload) is payload

    def test_valid_json_object_string_is_parsed(self):
        """A valid JSON object string is parsed into a dict."""
        raw = '{"tools": [{"name": "search"}]}'
        assert lenient_json_dict(raw) == {"tools": [{"name": "search"}]}

    def test_valid_json_array_is_wrapped(self):
        """A valid JSON array is not a dict, so it is wrapped."""
        assert lenient_json_dict("[1, 2, 3]") == {"value": [1, 2, 3]}

    @pytest.mark.parametrize(
        "raw,expected_value",
        [
            ('"hello"', "hello"),
            ("42", 42),
            ("true", True),
            ("null", None),
        ],
    )
    def test_valid_json_primitive_is_wrapped(self, raw, expected_value):
        """Valid JSON primitives (strings, numbers, bools, null) are wrapped."""
        assert lenient_json_dict(raw) == {"value": expected_value}

    def test_invalid_json_string_is_wrapped_verbatim(self):
        """Malformed JSON strings do not raise; they are wrapped verbatim."""
        raw = "not valid json {"
        result = lenient_json_dict(raw, context="mcp initialize")
        assert result == {"value": raw}

    def test_empty_string_is_wrapped(self):
        """An empty string from the FFI is wrapped, never raised."""
        assert lenient_json_dict("") == {"value": ""}

    def test_non_string_non_dict_is_wrapped(self):
        """Arbitrary Python objects (ints, lists, None) are wrapped."""
        assert lenient_json_dict(123) == {"value": 123}
        assert lenient_json_dict([1, 2]) == {"value": [1, 2]}
        assert lenient_json_dict(None) == {"value": None}

    def test_massive_invalid_payload_is_preserved(self):
        """Large invalid payloads are preserved entirely for debugging."""
        massive = "x" * 10_000
        result = lenient_json_dict(massive)
        assert result["value"] == massive
        assert len(result["value"]) == 10_000

@pytest.fixture
def mcp_server_mock():
    """A mock ``McpServerPy`` with async methods returning raw FFI payloads."""
    server = Mock()
    server.initialize = AsyncMock()
    server.list_tools = AsyncMock()
    server.call_tool = AsyncMock()
    return server


@pytest.fixture
def api(mcp_server_mock):
    """A ``McpAPI`` bound to the mock server."""
    return McpAPI(mcp_server_mock)


class TestMcpAPIConstruction:
    """Tests for the constructor and attribute storage."""

    def test_stores_server_reference_by_identity(self, mcp_server_mock):
        """``McpAPI`` keeps the FFI server reference without copying it."""
        api = McpAPI(mcp_server_mock)
        assert api._mcp is mcp_server_mock

    def test_uses_slots_for_memory_efficiency(self, api):
        """``McpAPI`` uses ``__slots__`` so arbitrary attributes are rejected."""
        with pytest.raises(AttributeError):
            api.arbitrary_state = "should fail"


class TestMcpAPIInitialize:
    """Tests for ``initialize()`` — the MCP handshake."""

    @pytest.mark.asyncio
    async def test_parses_valid_handshake(self, api, mcp_server_mock):
        """A valid JSON handshake is returned as a structured dict."""
        mcp_server_mock.initialize.return_value = json.dumps({
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "irvin", "version": "1.0.0"},
            "capabilities": {"tools": {}, "logging": {}},
        })

        result = await api.initialize()

        assert result["protocolVersion"] == "2024-11-05"
        assert result["serverInfo"]["name"] == "irvin"
        mcp_server_mock.initialize.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_handles_dict_passthrough(self, api, mcp_server_mock):
        """If the Rust FFI returns a pre-parsed dict, it passes through."""
        payload = {"protocolVersion": "2024-11-05"}
        mcp_server_mock.initialize.return_value = payload

        result = await api.initialize()
        assert result is payload

    @pytest.mark.asyncio
    async def test_degrades_gracefully_on_invalid_json(self, api, mcp_server_mock):
        """A malformed handshake does not crash the event loop."""
        mcp_server_mock.initialize.return_value = "invalid json {"

        result = await api.initialize()
        assert result == {"value": "invalid json {"}

    @pytest.mark.asyncio
    async def test_degrades_gracefully_on_empty_response(self, api, mcp_server_mock):
        """An empty handshake response is wrapped safely."""
        mcp_server_mock.initialize.return_value = ""

        result = await api.initialize()
        assert result == {"value": ""}

    @pytest.mark.asyncio
    async def test_propagates_ffi_exceptions(self, api, mcp_server_mock):
        """If the Rust FFI raises, the exception propagates to the caller."""
        mcp_server_mock.initialize.side_effect = RuntimeError("Rust panic")

        with pytest.raises(RuntimeError, match="Rust panic"):
            await api.initialize()


class TestMcpAPIListTools:
    """Tests for ``list_tools()`` — the tool discovery endpoint."""

    @pytest.mark.asyncio
    async def test_parses_tool_catalog(self, api, mcp_server_mock):
        """A valid tool catalog is parsed into a dict with a ``tools`` list."""
        mcp_server_mock.list_tools.return_value = json.dumps({
            "tools": [
                {"name": "memory_search", "description": "Search memory"},
                {"name": "engram_store", "description": "Store engram"},
            ],
        })

        result = await api.list_tools()

        assert isinstance(result, dict)
        assert len(result["tools"]) == 2
        assert result["tools"][0]["name"] == "memory_search"
        mcp_server_mock.list_tools.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_handles_empty_catalog(self, api, mcp_server_mock):
        """An empty tool catalog is parsed as ``{"tools": []}``."""
        mcp_server_mock.list_tools.return_value = json.dumps({"tools": []})

        assert await api.list_tools() == {"tools": []}

    @pytest.mark.asyncio
    async def test_handles_empty_object(self, api, mcp_server_mock):
        """A completely empty JSON object parses to an empty dict."""
        mcp_server_mock.list_tools.return_value = "{}"
        assert await api.list_tools() == {}

    @pytest.mark.asyncio
    async def test_wraps_invalid_json(self, api, mcp_server_mock):
        """A malformed catalog is wrapped, preventing discovery crashes."""
        mcp_server_mock.list_tools.return_value = "broken {"

        result = await api.list_tools()
        assert result == {"value": "broken {"}

    @pytest.mark.asyncio
    async def test_wraps_array_response(self, api, mcp_server_mock):
        """If the FFI mistakenly returns a JSON array, it is wrapped."""
        mcp_server_mock.list_tools.return_value = '[{"name": "tool1"}]'

        result = await api.list_tools()
        assert result == {"value": [{"name": "tool1"}]}


class TestMcpAPICallTool:
    """Tests for ``call_tool()`` — tool invocation."""

    @pytest.mark.asyncio
    async def test_serializes_params_to_json_string(self, api, mcp_server_mock):
        """The params dict is serialized to a JSON string before the FFI call."""
        mcp_server_mock.call_tool.return_value = json.dumps({
            "content": [{"type": "text", "text": '{"count": 5}'}],
            "isError": False,
        })

        params = {"name": "memory_search", "arguments": {"query": "auth"}}
        result = await api.call_tool(params)

        mcp_server_mock.call_tool.assert_awaited_once()
        sent_arg = mcp_server_mock.call_tool.call_args[0][0]

        assert isinstance(sent_arg, str)
        parsed_sent = json.loads(sent_arg)
        assert parsed_sent["name"] == "memory_search"
        assert parsed_sent["arguments"]["query"] == "auth"
        assert result["isError"] is False

    @pytest.mark.asyncio
    async def test_none_params_passes_none_to_ffi(self, api, mcp_server_mock):
        """Passing ``None`` as params skips serialization and forwards ``None``."""
        mcp_server_mock.call_tool.return_value = json.dumps({"isError": False})

        await api.call_tool(None)
        mcp_server_mock.call_tool.assert_awaited_once_with(None)

    @pytest.mark.asyncio
    async def test_empty_dict_params_passes_none_to_ffi(self, api, mcp_server_mock):
        """An empty params dict evaluates falsy and forwards ``None``."""
        mcp_server_mock.call_tool.return_value = json.dumps({"isError": False})

        await api.call_tool({})
        mcp_server_mock.call_tool.assert_awaited_once_with(None)

    @pytest.mark.asyncio
    async def test_handles_complex_nested_arguments(self, api, mcp_server_mock):
        """Deeply nested arguments are serialized correctly."""
        mcp_server_mock.call_tool.return_value = json.dumps({"isError": False})

        complex_params = {
            "name": "graph_query",
            "arguments": {
                "seeds": ["main", "auth"],
                "depth": 3,
                "filters": {"include_tests": False, "tags": ["core"]},
            },
        }
        await api.call_tool(complex_params)

        sent_arg = mcp_server_mock.call_tool.call_args[0][0]
        assert json.loads(sent_arg) == complex_params

    @pytest.mark.asyncio
    async def test_wraps_invalid_json_response(self, api, mcp_server_mock):
        """A malformed response from tool invocation is wrapped safely."""
        mcp_server_mock.call_tool.return_value = "not json {"

        result = await api.call_tool({"name": "test_tool"})
        assert result == {"value": "not json {"}

    @pytest.mark.asyncio
    async def test_propagates_ffi_exceptions(self, api, mcp_server_mock):
        """If the Rust FFI raises during ``call_tool``, it propagates."""
        mcp_server_mock.call_tool.side_effect = ConnectionError("Pipe broken")

        with pytest.raises(ConnectionError, match="Pipe broken"):
            await api.call_tool({"name": "test"})


class TestMcpAPIServerLifecycle:
    """Tests for ``run_stdio()`` and ``run_sse()`` transport delegation."""

    @pytest.mark.asyncio
    async def test_run_stdio_delegates_to_mcp_server_module(self, api):
        """``run_stdio`` imports and awaits the stdio server loop."""
        with patch(
            "irvin.mcp_server.run_stdio_server", new_callable=AsyncMock
        ) as mock_run:
            await api.run_stdio()
            mock_run.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_run_sse_uses_default_parameters(self, api):
        """``run_sse`` defaults to ``localhost:3000`` when no args are given."""
        with patch(
            "irvin.mcp_server.run_sse_server", new_callable=AsyncMock
        ) as mock_run:
            await api.run_sse()
            mock_run.assert_awaited_once_with("localhost", 3000)

    @pytest.mark.asyncio
    async def test_run_sse_passes_custom_parameters(self, api):
        """``run_sse`` forwards custom host and port to the transport layer."""
        with patch(
            "irvin.mcp_server.run_sse_server", new_callable=AsyncMock
        ) as mock_run:
            await api.run_sse(host="0.0.0.0", port=8080)
            mock_run.assert_awaited_once_with("0.0.0.0", 8080)

    @pytest.mark.asyncio
    async def test_run_sse_does_not_validate_host(self, api):
        """``run_sse`` passes empty strings directly to the transport layer."""
        with patch(
            "irvin.mcp_server.run_sse_server", new_callable=AsyncMock
        ) as mock_run:
            await api.run_sse(host="")
            mock_run.assert_awaited_once_with("", 3000)

    @pytest.mark.asyncio
    async def test_run_sse_does_not_validate_port_range(self, api):
        """``run_sse`` passes out-of-range ports directly to the transport layer."""
        with patch(
            "irvin.mcp_server.run_sse_server", new_callable=AsyncMock
        ) as mock_run:
            await api.run_sse(port=0)
            mock_run.assert_awaited_with("localhost", 0)

            await api.run_sse(port=70000)
            mock_run.assert_awaited_with("localhost", 70000)


class TestMcpAPIIntegration:
    """End-to-end workflows simulating real AI assistant interactions."""

    @pytest.mark.asyncio
    async def test_full_mcp_handshake_and_invocation(self):
        """Simulates a complete MCP session: init -> discover -> invoke."""
        server = Mock()
        server.initialize = AsyncMock(return_value=json.dumps({
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "irvin", "version": "1.0.0"},
            "capabilities": {"tools": {}},
        }))
        server.list_tools = AsyncMock(return_value=json.dumps({
            "tools": [
                {
                    "name": "memory_search",
                    "description": "Search long-term memory",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                }
            ],
        }))
        server.call_tool = AsyncMock(return_value=json.dumps({
            "content": [{"type": "text", "text": '{"count": 2}'}],
            "isError": False,
        }))

        api = McpAPI(server)

        info = await api.initialize()
        assert info["protocolVersion"] == "2024-11-05"

        catalog = await api.list_tools()
        assert catalog["tools"][0]["name"] == "memory_search"

        result = await api.call_tool({
            "name": "memory_search",
            "arguments": {"query": "auth pattern", "top_k": 5},
        })
        assert result["isError"] is False
        assert '"count": 2' in result["content"][0]["text"]

    @pytest.mark.asyncio
    async def test_tool_error_response_passthrough(self):
        """Tool-level errors are passed to the client without Python handling."""
        server = Mock()
        server.call_tool = AsyncMock(return_value=json.dumps({
            "content": [{"type": "text", "text": "Subsystem not configured"}],
            "isError": True,
        }))

        api = McpAPI(server)
        result = await api.call_tool({"name": "historian_query", "arguments": {}})

        assert result["isError"] is True
        assert "Subsystem not configured" in result["content"][0]["text"]

    @pytest.mark.asyncio
    async def test_concurrent_invocations_do_not_share_state(self):
        """Concurrent tool calls must not corrupt each other's arguments."""
        server = Mock()

        async def mock_call_tool(params_json):
            await asyncio.sleep(0.01)
            params = json.loads(params_json) if params_json else {}
            return json.dumps({"echo": params.get("name", "none"), "isError": False})

        server.call_tool = AsyncMock(side_effect=mock_call_tool)
        api = McpAPI(server)

        tasks = [
            api.call_tool({"name": f"tool_{i}", "arguments": {}})
            for i in range(50)
        ]
        results = await asyncio.gather(*tasks)

        assert len(results) == 50
        for i, res in enumerate(results):
            assert res["echo"] == f"tool_{i}"
            assert res["isError"] is False

    @pytest.mark.asyncio
    async def test_massive_payload_handling(self):
        """The API handles near-limit JSON payloads without choking."""
        server = Mock()
        massive_string = "x" * (500 * 1024)
        server.call_tool = AsyncMock(return_value=json.dumps({
            "content": [{"type": "text", "text": massive_string}],
            "isError": False,
        }))

        api = McpAPI(server)
        result = await api.call_tool({"name": "large_data", "arguments": {}})

        assert len(result["content"][0]["text"]) == 500 * 1024
