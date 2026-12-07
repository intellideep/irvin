"""Unit tests for the Irvin MCP stdio server module."""

from __future__ import annotations

import json
import asyncio
import sys
import types
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from irvin import mcp_server
from irvin.mcp_server import (
    DEFAULT_CONFIG_FILENAME,
    MAX_TOOL_ARGUMENTS_BYTES,
    SERVER_NAME,
    _load_session_config,
    _log,
    _build_list_tools_handler,
    _build_call_tool_handler,
    _run,
    _safe_json_dumps,
    _serve,
    _validate_arguments,
    main,
)


class TestSafeJsonDumps:

    def test_serializes_dict(self) -> None:
        payload = {"name": "test", "count": 3}
        assert json.loads(_safe_json_dumps(payload, "ctx")) == payload

    def test_serializes_list(self) -> None:
        payload = [1, 2, 3, None, True]
        assert json.loads(_safe_json_dumps(payload, "ctx")) == payload

    def test_serializes_primitive(self) -> None:
        assert _safe_json_dumps("hello", "ctx") == '"hello"'
        assert _safe_json_dumps(42, "ctx") == "42"

    def test_raises_value_error_with_context_on_unserializable(self) -> None:
        bad = {"key": {1, 2, 3}}
        with pytest.raises(ValueError) as exc:
            _safe_json_dumps(bad, "my_context")
        message = str(exc.value)
        assert "my_context" in message
        assert "Failed to serialize" in message

    def test_preserves_original_exception_chain(self) -> None:
        bad = {"key": object()}
        with pytest.raises(ValueError) as exc:
            _safe_json_dumps(bad, "ctx")
        assert exc.value.__cause__ is not None


class TestValidateArguments:

    def test_none_is_allowed(self) -> None:
        _validate_arguments(None)

    def test_empty_dict_is_allowed(self) -> None:
        _validate_arguments({})

    def test_typical_payload_passes(self) -> None:
        _validate_arguments({"query": "test", "top_k": 5, "filter": ["a", "b"]})

    def test_payload_just_under_limit_passes(self) -> None:
        payload = {"data": "a" * (MAX_TOOL_ARGUMENTS_BYTES - 64)}
        _validate_arguments(payload)

    def test_oversized_payload_raises(self) -> None:
        payload = {"data": "x" * (MAX_TOOL_ARGUMENTS_BYTES + 1)}
        with pytest.raises(ValueError, match="Tool arguments too large"):
            _validate_arguments(payload)

    def test_multibyte_characters_count_as_bytes_not_chars(self) -> None:
        payload = {"data": "\U0001f600" * (MAX_TOOL_ARGUMENTS_BYTES // 4 + 1)}
        with pytest.raises(ValueError):
            _validate_arguments(payload)


class TestLoadSessionConfig:

    def test_reads_utf8_file(self, tmp_path: Path) -> None:
        cfg = tmp_path / DEFAULT_CONFIG_FILENAME
        cfg.write_text('{"workspace_path": "/tmp"}', encoding="utf-8")
        assert _load_session_config(cfg) == '{"workspace_path": "/tmp"}'

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Session config file not found"):
            _load_session_config(tmp_path / "missing.json")

    def test_directory_path_raises_value_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not a regular file"):
            _load_session_config(tmp_path)


class TestBuildListToolsHandler:

    @pytest.mark.asyncio
    async def test_parses_rust_payload_into_mcp_tools(self) -> None:
        dispatcher = AsyncMock()
        dispatcher.list_tools.return_value = json.dumps({
            "tools": [{
                "name": "memory_search",
                "description": "Search memory",
                "inputSchema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }]
        })

        handler = _build_list_tools_handler(dispatcher)
        result = await handler(None, None)

        assert len(result.tools) == 1
        assert result.tools[0].name == "memory_search"
        assert result.tools[0].description == "Search memory"

    @pytest.mark.asyncio
    async def test_forwards_dispatcher_errors(self) -> None:
        dispatcher = AsyncMock()
        dispatcher.list_tools.side_effect = RuntimeError("Rust panic")

        handler = _build_list_tools_handler(dispatcher)
        with pytest.raises(RuntimeError, match="Rust panic"):
            await handler(None, None)


class TestBuildCallToolHandler:

    @pytest.mark.asyncio
    async def test_serializes_params_and_wraps_in_text_content(self) -> None:
        dispatcher = AsyncMock()
        dispatcher.call_tool.return_value = '{"result": 42}'

        handler = _build_call_tool_handler(dispatcher)

        params = MagicMock()
        params.name = "memory_index"
        params.arguments = {"content": "hello"}

        result = await handler(None, params)

        dispatcher.call_tool.assert_awaited_once()
        sent = dispatcher.call_tool.await_args.args[0]
        assert json.loads(sent) == {
            "name": "memory_index",
            "arguments": {"content": "hello"},
        }

        assert getattr(result, "is_error", None) is False
        assert len(result.content) == 1
        assert result.content[0].type == "text"
        assert result.content[0].text == '{"result": 42}'

    @pytest.mark.asyncio
    async def test_passes_empty_dict_when_arguments_none(self) -> None:
        dispatcher = AsyncMock()
        dispatcher.call_tool.return_value = "{}"

        handler = _build_call_tool_handler(dispatcher)

        params = MagicMock()
        params.name = "ping"
        params.arguments = None

        await handler(None, params)

        sent = json.loads(dispatcher.call_tool.await_args.args[0])
        assert sent == {"name": "ping", "arguments": {}}

    @pytest.mark.asyncio
    async def test_validates_argument_size_before_dispatch(self) -> None:
        dispatcher = AsyncMock()
        handler = _build_call_tool_handler(dispatcher)

        params = MagicMock()
        params.name = "memory_index"
        params.arguments = {"data": "x" * (MAX_TOOL_ARGUMENTS_BYTES + 1)}

        with pytest.raises(ValueError, match="Tool arguments too large"):
            await handler(None, params)

        dispatcher.call_tool.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_returns_error_block_on_dispatcher_exception(self) -> None:
        dispatcher = AsyncMock()
        dispatcher.call_tool.side_effect = RuntimeError("boom")

        handler = _build_call_tool_handler(dispatcher)

        params = MagicMock()
        params.name = "memory_index"
        params.arguments = {"content": "hi"}

        result = await handler(None, params)

        assert getattr(result, "is_error", None) is True
        assert len(result.content) == 1
        assert result.content[0].type == "text"
        assert "boom" in result.content[0].text


class TestServe:

    @pytest.mark.asyncio
    async def test_runs_app_with_streams_from_stdio_server(self) -> None:
        engine = MagicMock()
        engine.mcp = MagicMock()

        read_stream, write_stream = object(), object()

        @asynccontextmanager
        async def fake_stdio():
            yield (read_stream, write_stream)

        app_instance = MagicMock()
        app_instance.run = AsyncMock()
        app_instance.create_initialization_options.return_value = {"options": True}

        mock_list_handler = MagicMock()
        mock_call_handler = MagicMock()

        with (
            patch.object(mcp_server, "stdio_server", fake_stdio),
            patch.object(mcp_server, "Server", return_value=app_instance) as server_cls,
            patch.object(mcp_server, "_build_list_tools_handler", return_value=mock_list_handler) as build_list_mock,
            patch.object(mcp_server, "_build_call_tool_handler", return_value=mock_call_handler) as build_call_mock,
        ):
            await _serve(engine)

        build_list_mock.assert_called_once_with(engine.mcp)
        build_call_mock.assert_called_once_with(engine.mcp)

        server_cls.assert_called_once_with(
            SERVER_NAME,
            on_list_tools=mock_list_handler,
            on_call_tool=mock_call_handler,
        )
        app_instance.run.assert_awaited_once_with(
            read_stream,
            write_stream,
            {"options": True},
        )


class TestRun:

    @staticmethod
    def _install_core_stub():
        """Provide a stub irvin.irvin_core module so patch targets resolve.

        ``_run`` imports ``IrvinEnginePy`` from ``irvin.irvin_core`` at call
        time; the compiled extension is not available in the test env, so we
        register a lightweight stub module in ``sys.modules``.
        """
        core = types.ModuleType("irvin.irvin_core")
        core.IrvinEnginePy = MagicMock()
        return patch.dict(sys.modules, {"irvin.irvin_core": core}), core

    @pytest.mark.asyncio
    async def test_happy_path_creates_serves_and_shuts_down(self) -> None:
        created = MagicMock()
        created.shutdown = AsyncMock()

        core_patch, _core = self._install_core_stub()
        with (
            core_patch,
            patch("irvin.irvin_core.IrvinEnginePy.create", new_callable=AsyncMock, return_value=created) as create_mock,
            patch.object(mcp_server, "_serve", AsyncMock()) as serve_mock,
        ):
            await _run('{"workspace_path": "/tmp"}')

        create_mock.assert_awaited_once_with('{"workspace_path": "/tmp"}')
        serve_mock.assert_awaited_once_with(created)
        created.shutdown.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_shutdown_runs_even_when_serve_raises(self) -> None:
        created = MagicMock()
        created.shutdown = AsyncMock()

        core_patch, _core = self._install_core_stub()
        with (
            core_patch,
            patch("irvin.irvin_core.IrvinEnginePy.create", new_callable=AsyncMock, return_value=created),
            patch.object(mcp_server, "_serve", AsyncMock(side_effect=RuntimeError("boom"))),
        ):
            with pytest.raises(RuntimeError, match="boom"):
                await _run("{}")

        created.shutdown.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cancelled_error_propagates_and_still_shuts_down(self) -> None:
        created = MagicMock()
        created.shutdown = AsyncMock()

        core_patch, _core = self._install_core_stub()
        with (
            core_patch,
            patch("irvin.irvin_core.IrvinEnginePy.create", new_callable=AsyncMock, return_value=created),
            patch.object(mcp_server, "_serve", AsyncMock(side_effect=asyncio.CancelledError())),
        ):
            with pytest.raises(asyncio.CancelledError):
                await _run("{}")

        created.shutdown.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_shutdown_failure_is_swallowed_but_logged(self, capsys) -> None:
        created = MagicMock()
        created.shutdown = AsyncMock(side_effect=RuntimeError("shutdown broke"))

        core_patch, _core = self._install_core_stub()
        with (
            core_patch,
            patch("irvin.irvin_core.IrvinEnginePy.create", new_callable=AsyncMock, return_value=created),
            patch.object(mcp_server, "_serve", AsyncMock()),
        ):
            await _run("{}")

        err = capsys.readouterr().err
        assert "shutdown broke" in err


class TestMain:

    def test_too_many_arguments_exits_with_code_2(self) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["a.json", "b.json"])
        assert exc.value.code == 2

    def test_missing_config_file_exits_with_code_1(self, tmp_path: Path) -> None:
        missing = tmp_path / "nope.json"
        with pytest.raises(SystemExit) as exc:
            main([str(missing)])
        assert exc.value.code == 1

    def test_runs_event_loop_with_loaded_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = tmp_path / DEFAULT_CONFIG_FILENAME
        cfg.write_text('{"workspace_path": "/tmp"}', encoding="utf-8")

        captured: dict[str, Any] = {}

        async def fake_run(session_json: str) -> None:
            captured["session_json"] = session_json

        monkeypatch.setattr(mcp_server, "_run", fake_run)
        monkeypatch.chdir(tmp_path)

        main([])
        assert captured["session_json"] == '{"workspace_path": "/tmp"}'

        other = tmp_path / "custom.json"
        other.write_text('{"custom": true}', encoding="utf-8")
        main([str(other)])
        assert captured["session_json"] == '{"custom": true}'


class TestConstants:

    def test_server_name_is_irvin(self) -> None:
        assert SERVER_NAME == "irvin"

    def test_default_config_filename(self) -> None:
        assert DEFAULT_CONFIG_FILENAME == ".irvin.json"

    def test_max_arguments_is_exactly_one_mebibyte(self) -> None:
        assert MAX_TOOL_ARGUMENTS_BYTES == 1_048_576
        assert MAX_TOOL_ARGUMENTS_BYTES == 1024 * 1024
