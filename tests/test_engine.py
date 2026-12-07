"""Tests for irvin._engine configuration resolution and workspace discovery.

These tests cover the pure helper functions and the create_engine assembly
logic without requiring a running Rust engine. The create_engine tests mock
IrvinEnginePy.create at the module boundary to capture the JSON payload
that would be sent to the Rust side, verifying the precedence chain and
path resolution without initializing any real subsystem.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture
def mock_irvin_engine_py() -> MagicMock:
    """Provide a mock IrvinEnginePy with an async create method.

    The mock records every call so tests can inspect the JSON payload
    that create_engine would have sent to the real Rust boundary.
    """
    mock_cls = MagicMock()
    mock_cls.create = AsyncMock(return_value=MagicMock())
    return mock_cls


@pytest.fixture
def engine_module(mock_irvin_engine_py: MagicMock) -> Any:
    """Import irvin._engine with IrvinEnginePy mocked out.

    This fixture patches the symbol directly in the _engine module namespace
    after import, rather than relying on package-level attribute resolution.
    This approach is robust regardless of whether the Rust binary extension
    is compiled, because it replaces the reference that create_engine actually
    uses at call time. The module is removed from sys.modules after each test
    to prevent state leakage between test cases.
    """
    if "irvin._engine" in sys.modules:
        del sys.modules["irvin._engine"]

    from irvin import _engine

    _engine.IrvinEnginePy = mock_irvin_engine_py

    yield _engine

    if "irvin._engine" in sys.modules:
        del sys.modules["irvin._engine"]

class TestFindWorkspace:
    def test_returns_directory_containing_irvin_json(
        self, tmp_path: Path, engine_module: Any
    ) -> None:
        nested = tmp_path / "a" / "b" / "c"
        nested.mkdir(parents=True)
        (tmp_path / ".irvin.json").write_text("{}")

        result = engine_module.find_workspace(str(nested))

        assert result == tmp_path.resolve()

    def test_returns_start_directory_when_no_config_exists(
        self, tmp_path: Path, engine_module: Any
    ) -> None:
        nested = tmp_path / "project"
        nested.mkdir()

        result = engine_module.find_workspace(str(nested))

        assert result == nested.resolve()

    def test_prefers_closest_config_file(
        self, tmp_path: Path, engine_module: Any
    ) -> None:
        outer = tmp_path / "outer"
        inner = outer / "inner"
        inner.mkdir(parents=True)
        (outer / ".irvin.json").write_text('{"level": "outer"}')
        (inner / ".irvin.json").write_text('{"level": "inner"}')

        result = engine_module.find_workspace(str(inner))

        assert result == inner.resolve()

    def test_uses_cwd_when_start_is_none(
        self, tmp_path: Path, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".irvin.json").write_text("{}")

        result = engine_module.find_workspace(None)

        assert result == tmp_path.resolve()

    def test_ignores_directory_named_irvin_json(
        self, tmp_path: Path, engine_module: Any
    ) -> None:
        fake_config = tmp_path / ".irvin.json"
        fake_config.mkdir()

        result = engine_module.find_workspace(str(tmp_path))

        assert result == tmp_path.resolve()


class TestLoadWorkspaceConfig:
    def test_returns_parsed_json_from_file(
        self, tmp_path: Path, engine_module: Any
    ) -> None:
        config_data = {"workspace_id": "test-123", "enable_lsp": True}
        (tmp_path / ".irvin.json").write_text(json.dumps(config_data))

        result = engine_module.load_workspace_config(tmp_path)

        assert result == config_data

    def test_returns_empty_dict_when_file_missing(
        self, tmp_path: Path, engine_module: Any
    ) -> None:
        result = engine_module.load_workspace_config(tmp_path)

        assert result == {}

    def test_returns_empty_dict_on_invalid_json(
        self, tmp_path: Path, engine_module: Any
    ) -> None:
        (tmp_path / ".irvin.json").write_text("{not valid json")

        result = engine_module.load_workspace_config(tmp_path)

        assert result == {}

    def test_returns_empty_dict_when_path_is_directory(
        self, tmp_path: Path, engine_module: Any
    ) -> None:
        fake_config = tmp_path / ".irvin.json"
        fake_config.mkdir()

        result = engine_module.load_workspace_config(tmp_path)

        assert result == {}

    def test_handles_utf8_content(
        self, tmp_path: Path, engine_module: Any
    ) -> None:
        config_data = {"goal": "Implementar autenticación con JWT"}
        (tmp_path / ".irvin.json").write_text(
            json.dumps(config_data), encoding="utf-8"
        )

        result = engine_module.load_workspace_config(tmp_path)

        assert result["goal"] == "Implementar autenticación con JWT"


class TestEnvBool:
    def test_true_values(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for value in ("1", "true", "True", "TRUE", "yes", "Yes", "on", "ON"):
            monkeypatch.setenv("TEST_BOOL", value)
            assert engine_module._env_bool("TEST_BOOL", False) is True

    def test_false_values(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for value in ("0", "false", "no", "off", "anything", "2"):
            monkeypatch.setenv("TEST_BOOL", value)
            assert engine_module._env_bool("TEST_BOOL", True) is False

    def test_returns_default_when_unset(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEST_BOOL_UNSET", raising=False)

        assert engine_module._env_bool("TEST_BOOL_UNSET", True) is True
        assert engine_module._env_bool("TEST_BOOL_UNSET", False) is False

    def test_returns_default_when_blank(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_BOOL", "   ")

        assert engine_module._env_bool("TEST_BOOL", True) is True

    def test_strips_whitespace(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_BOOL", "  true  ")

        assert engine_module._env_bool("TEST_BOOL", False) is True


class TestLoadEnvSubsystems:
    def test_returns_parsed_json(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        subsystems = {"lsp": {"request_timeout_ms": 5000}}
        monkeypatch.setenv("IRVIN_SUBSYSTEMS_CONFIG", json.dumps(subsystems))

        result = engine_module._load_env_subsystems()

        assert result == subsystems

    def test_returns_none_when_unset(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("IRVIN_SUBSYSTEMS_CONFIG", raising=False)

        assert engine_module._load_env_subsystems() is None

    def test_returns_none_when_blank(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("IRVIN_SUBSYSTEMS_CONFIG", "   ")

        assert engine_module._load_env_subsystems() is None

    def test_raises_value_error_on_invalid_json(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("IRVIN_SUBSYSTEMS_CONFIG", "{bad json")

        with pytest.raises(ValueError, match="IRVIN_SUBSYSTEMS_CONFIG"):
            engine_module._load_env_subsystems()


class TestResolveConfig:
    def test_explicit_wins_over_everything(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_VAR", "from_env")

        result = engine_module._resolve_config(
            explicit="from_arg",
            config_key="key",
            config={"key": "from_config"},
            env_name="TEST_VAR",
            fallback="from_fallback",
        )

        assert result == "from_arg"

    def test_config_wins_when_explicit_is_none(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_VAR", "from_env")

        result = engine_module._resolve_config(
            explicit=None,
            config_key="key",
            config={"key": "from_config"},
            env_name="TEST_VAR",
            fallback="from_fallback",
        )

        assert result == "from_config"

    def test_env_string_wins_when_config_missing(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_VAR", "from_env")

        result = engine_module._resolve_config(
            explicit=None,
            config_key="key",
            config={},
            env_name="TEST_VAR",
            fallback="from_fallback",
        )

        assert result == "from_env"

    def test_env_bool_parsed_with_default_true(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_BOOL", "0")

        result = engine_module._resolve_config(
            explicit=None,
            config_key="key",
            config={},
            env_name="TEST_BOOL",
            env_default=True,
        )

        assert result is False

    def test_env_bool_parsed_with_default_false(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_BOOL", "1")

        result = engine_module._resolve_config(
            explicit=None,
            config_key="key",
            config={},
            env_name="TEST_BOOL",
            env_default=False,
        )

        assert result is True

    def test_env_bool_uses_default_when_unset(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEST_BOOL_UNSET", raising=False)

        result = engine_module._resolve_config(
            explicit=None,
            config_key="key",
            config={},
            env_name="TEST_BOOL_UNSET",
            env_default=True,
        )

        assert result is True

    def test_fallback_when_everything_misses(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEST_VAR", raising=False)

        result = engine_module._resolve_config(
            explicit=None,
            config_key="key",
            config={},
            env_name="TEST_VAR",
            fallback="from_fallback",
        )

        assert result == "from_fallback"

    def test_returns_none_when_no_fallback_provided(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEST_VAR", raising=False)

        result = engine_module._resolve_config(
            explicit=None,
            config_key="key",
            config={},
            env_name="TEST_VAR",
        )

        assert result is None

    def test_env_skipped_when_env_name_is_none(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = engine_module._resolve_config(
            explicit=None,
            config_key="key",
            config={},
            env_name=None,
            fallback="from_fallback",
        )

        assert result == "from_fallback"

    def test_empty_env_string_treated_as_missing(
        self, engine_module: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_VAR", "")

        result = engine_module._resolve_config(
            explicit=None,
            config_key="key",
            config={},
            env_name="TEST_VAR",
            fallback="from_fallback",
        )

        assert result == "from_fallback"

    def test_explicit_false_is_not_treated_as_none(
        self, engine_module: Any
    ) -> None:
        result = engine_module._resolve_config(
            explicit=False,
            config_key="key",
            config={"key": True},
            fallback=True,
        )

        assert result is False

    def test_explicit_zero_is_not_treated_as_none(
        self, engine_module: Any
    ) -> None:
        result = engine_module._resolve_config(
            explicit=0,
            config_key="key",
            config={"key": 42},
            fallback=99,
        )

        assert result == 0

    def test_explicit_empty_string_is_not_treated_as_none(
        self, engine_module: Any
    ) -> None:
        result = engine_module._resolve_config(
            explicit="",
            config_key="key",
            config={"key": "from_config"},
            fallback="from_fallback",
        )

        assert result == ""


class TestCreateEngine:
    @pytest.mark.asyncio
    async def test_rejects_non_positive_budget(
        self, engine_module: Any
    ) -> None:
        with pytest.raises(ValueError, match="session_budget_usd"):
            await engine_module.create_engine(session_budget_usd=0)

        with pytest.raises(ValueError, match="session_budget_usd"):
            await engine_module.create_engine(session_budget_usd=-5.0)

    @pytest.mark.asyncio
    async def test_rejects_non_positive_budget_includes_value(
        self, engine_module: Any
    ) -> None:
        with pytest.raises(ValueError, match=r"got -10\.5"):
            await engine_module.create_engine(session_budget_usd=-10.5)

    @pytest.mark.asyncio
    async def test_passes_session_config_as_json_to_rust(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("IRVIN_WORKSPACE_PATH", raising=False)
        monkeypatch.delenv("IRVIN_MODELS_PATH", raising=False)
        monkeypatch.delenv("IRVIN_PROJECT_PATH", raising=False)
        monkeypatch.delenv("IRVIN_REDIS_URL", raising=False)
        monkeypatch.delenv("IRVIN_ENABLE_LSP", raising=False)
        monkeypatch.delenv("IRVIN_SUBSYSTEMS_CONFIG", raising=False)

        await engine_module.create_engine(
            workspace_path=str(tmp_path),
            models_path="/opt/models",
            repo_path="/opt/repo",
            redis_url="redis://localhost:6379",
            workspace_id="ws-42",
            enable_lsp=True,
            sandbox_disabled=False,
            session_budget_usd=5.0,
        )

        mock_irvin_engine_py.create.assert_awaited_once()
        raw_json = mock_irvin_engine_py.create.call_args[0][0]
        payload = json.loads(raw_json)

        assert payload["workspace_path"] == str(tmp_path.resolve())
        assert payload["models_path"] == "/opt/models"
        assert payload["repo_path"] == "/opt/repo"
        assert payload["redis_url"] == "redis://localhost:6379"
        assert payload["workspace_id"] == "ws-42"
        assert payload["enable_lsp"] is True
        assert payload["sandbox_disabled"] is False
        assert payload["session_budget_usd"] == 5.0

    @pytest.mark.asyncio
    async def test_workspace_config_overrides_defaults(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config_data = {
            "models_path": "/config/models",
            "original_path": "/config/repo",
            "redis_url": "redis://config-host:6379",
            "workspace_id": "config-ws",
            "enable_lsp": False,
            "sandbox_disabled": True,
            "session_budget_usd": 10.0,
        }
        (tmp_path / ".irvin.json").write_text(json.dumps(config_data))
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("IRVIN_WORKSPACE_PATH", raising=False)
        monkeypatch.delenv("IRVIN_MODELS_PATH", raising=False)
        monkeypatch.delenv("IRVIN_PROJECT_PATH", raising=False)
        monkeypatch.delenv("IRVIN_REDIS_URL", raising=False)
        monkeypatch.delenv("IRVIN_ENABLE_LSP", raising=False)
        monkeypatch.delenv("IRVIN_SUBSYSTEMS_CONFIG", raising=False)

        await engine_module.create_engine(workspace_path=str(tmp_path))

        raw_json = mock_irvin_engine_py.create.call_args[0][0]
        payload = json.loads(raw_json)

        assert payload["models_path"] == "/config/models"
        assert payload["repo_path"] == "/config/repo"
        assert payload["redis_url"] == "redis://config-host:6379"
        assert payload["workspace_id"] == "config-ws"
        assert payload["enable_lsp"] is False
        assert payload["sandbox_disabled"] is True
        assert payload["session_budget_usd"] == 10.0

    @pytest.mark.asyncio
    async def test_explicit_args_override_workspace_config(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config_data = {
            "models_path": "/config/models",
            "enable_lsp": False,
            "session_budget_usd": 10.0,
        }
        (tmp_path / ".irvin.json").write_text(json.dumps(config_data))
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("IRVIN_WORKSPACE_PATH", raising=False)
        monkeypatch.delenv("IRVIN_MODELS_PATH", raising=False)
        monkeypatch.delenv("IRVIN_SUBSYSTEMS_CONFIG", raising=False)

        await engine_module.create_engine(
            workspace_path=str(tmp_path),
            models_path="/explicit/models",
            enable_lsp=True,
            session_budget_usd=25.0,
        )

        raw_json = mock_irvin_engine_py.create.call_args[0][0]
        payload = json.loads(raw_json)

        assert payload["models_path"] == "/explicit/models"
        assert payload["enable_lsp"] is True
        assert payload["session_budget_usd"] == 25.0

    @pytest.mark.asyncio
    async def test_workspace_config_overrides_env_vars(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config_data = {
            "models_path": "/config/models",
            "redis_url": "redis://config-host:6379",
        }
        (tmp_path / ".irvin.json").write_text(json.dumps(config_data))
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("IRVIN_WORKSPACE_PATH", raising=False)
        monkeypatch.setenv("IRVIN_MODELS_PATH", "/env/models")
        monkeypatch.setenv("IRVIN_REDIS_URL", "redis://env-host:6379")
        monkeypatch.setenv("IRVIN_ENABLE_LSP", "0")
        monkeypatch.delenv("IRVIN_SUBSYSTEMS_CONFIG", raising=False)

        await engine_module.create_engine(workspace_path=str(tmp_path))

        raw_json = mock_irvin_engine_py.create.call_args[0][0]
        payload = json.loads(raw_json)

        assert payload["models_path"] == "/config/models"
        assert payload["redis_url"] == "redis://config-host:6379"
        assert payload["enable_lsp"] is False

    @pytest.mark.asyncio
    async def test_default_values_when_no_source_provides_them(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("IRVIN_WORKSPACE_PATH", raising=False)
        monkeypatch.delenv("IRVIN_MODELS_PATH", raising=False)
        monkeypatch.delenv("IRVIN_PROJECT_PATH", raising=False)
        monkeypatch.delenv("IRVIN_REDIS_URL", raising=False)
        monkeypatch.delenv("IRVIN_ENABLE_LSP", raising=False)
        monkeypatch.delenv("IRVIN_SANDBOX_DISABLED", raising=False)
        monkeypatch.delenv("IRVIN_SUBSYSTEMS_CONFIG", raising=False)

        await engine_module.create_engine(workspace_path=str(tmp_path))

        raw_json = mock_irvin_engine_py.create.call_args[0][0]
        payload = json.loads(raw_json)

        expected_models = str(Path.home() / ".irvin" / "models")
        assert payload["models_path"] == expected_models
        assert payload["repo_path"] == str(tmp_path.resolve())
        assert payload["redis_url"] == "memory://"
        assert payload["enable_lsp"] is True
        assert payload["sandbox_disabled"] is False
        assert "workspace_id" not in payload
        assert "subsystems" not in payload
        assert "session_budget_usd" not in payload

    @pytest.mark.asyncio
    async def test_subsystems_from_env_when_not_in_config(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("IRVIN_WORKSPACE_PATH", raising=False)
        subsystems = {"lsp": {"request_timeout_ms": 3000}}
        monkeypatch.setenv("IRVIN_SUBSYSTEMS_CONFIG", json.dumps(subsystems))

        await engine_module.create_engine(workspace_path=str(tmp_path))

        raw_json = mock_irvin_engine_py.create.call_args[0][0]
        payload = json.loads(raw_json)

        assert payload["subsystems"] == subsystems

    @pytest.mark.asyncio
    async def test_subsystems_from_config_override_env(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config_subsystems = {"lsp": {"request_timeout_ms": 5000}}
        (tmp_path / ".irvin.json").write_text(
            json.dumps({"subsystems": config_subsystems})
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("IRVIN_WORKSPACE_PATH", raising=False)
        env_subsystems = {"lsp": {"request_timeout_ms": 3000}}
        monkeypatch.setenv("IRVIN_SUBSYSTEMS_CONFIG", json.dumps(env_subsystems))

        await engine_module.create_engine(workspace_path=str(tmp_path))

        raw_json = mock_irvin_engine_py.create.call_args[0][0]
        payload = json.loads(raw_json)

        assert payload["subsystems"] == config_subsystems

    @pytest.mark.asyncio
    async def test_explicit_subsystems_override_everything(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config_subsystems = {"lsp": {"request_timeout_ms": 5000}}
        (tmp_path / ".irvin.json").write_text(
            json.dumps({"subsystems": config_subsystems})
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("IRVIN_WORKSPACE_PATH", raising=False)
        monkeypatch.setenv("IRVIN_SUBSYSTEMS_CONFIG", '{"lsp": {}}')

        explicit_subsystems = {"lsp": {"request_timeout_ms": 9999}}
        await engine_module.create_engine(
            workspace_path=str(tmp_path),
            subsystems=explicit_subsystems,
        )

        raw_json = mock_irvin_engine_py.create.call_args[0][0]
        payload = json.loads(raw_json)

        assert payload["subsystems"] == explicit_subsystems

    @pytest.mark.asyncio
    async def test_workspace_path_from_env_used_when_no_explicit_arg(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("IRVIN_WORKSPACE_PATH", str(tmp_path))
        monkeypatch.delenv("IRVIN_MODELS_PATH", raising=False)
        monkeypatch.delenv("IRVIN_PROJECT_PATH", raising=False)
        monkeypatch.delenv("IRVIN_REDIS_URL", raising=False)
        monkeypatch.delenv("IRVIN_ENABLE_LSP", raising=False)
        monkeypatch.delenv("IRVIN_SUBSYSTEMS_CONFIG", raising=False)

        await engine_module.create_engine()

        raw_json = mock_irvin_engine_py.create.call_args[0][0]
        payload = json.loads(raw_json)

        assert payload["workspace_path"] == str(tmp_path.resolve())

    @pytest.mark.asyncio
    async def test_returns_engine_instance_from_rust(
        self,
        engine_module: Any,
        mock_irvin_engine_py: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        expected_engine = MagicMock(name="fake_engine")
        mock_irvin_engine_py.create = AsyncMock(return_value=expected_engine)
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("IRVIN_WORKSPACE_PATH", raising=False)
        monkeypatch.delenv("IRVIN_SUBSYSTEMS_CONFIG", raising=False)

        result = await engine_module.create_engine(workspace_path=str(tmp_path))

        assert result is expected_engine
