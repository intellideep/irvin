"""Production tests for irvin.sandbox module."""
import pytest
from unittest.mock import AsyncMock, Mock
from irvin.sandbox import (
    SandboxAPI,
    SandboxResult,
)
from irvin.exceptions import IrvinValidationError


class TestSandboxResult:
    """Tests for SandboxResult dataclass."""

    def test_construction_basic(self):
        result = SandboxResult(exit_code=0, stdout="hello world", stderr="", duration_ms=150)
        assert result.exit_code == 0
        assert result.stdout == "hello world"
        assert result.stderr == ""
        assert result.duration_ms == 150
        assert result.timed_out is False
        assert result.seccomp_killed is False

    def test_construction_with_timeout(self):
        result = SandboxResult(
            exit_code=124, stdout="", stderr="Command timed out after 30s",
            duration_ms=30000, timed_out=True,
        )
        assert result.timed_out is True
        assert result.seccomp_killed is False

    def test_construction_with_seccomp_kill(self):
        result = SandboxResult(
            exit_code=159, stdout="", stderr="Blocked syscall attempted: mount",
            duration_ms=5, seccomp_killed=True,
        )
        assert result.seccomp_killed is True
        assert result.timed_out is False

    def test_from_ffi(self):
        mock_output = Mock()
        mock_output.exit_code = 0
        mock_output.stdout = "test output"
        mock_output.stderr = ""
        mock_output.duration_ms = 200
        mock_output.timed_out = False
        mock_output.seccomp_killed = False
        result = SandboxResult.from_ffi(mock_output)
        assert result.exit_code == 0
        assert result.stdout == "test output"
        assert result.duration_ms == 200
        assert result.timed_out is False
        assert result.seccomp_killed is False

    def test_from_ffi_with_failure(self):
        mock_output = Mock()
        mock_output.exit_code = 1
        mock_output.stdout = ""
        mock_output.stderr = "compilation error"
        mock_output.duration_ms = 500
        mock_output.timed_out = False
        mock_output.seccomp_killed = False
        result = SandboxResult.from_ffi(mock_output)
        assert result.exit_code == 1
        assert result.stderr == "compilation error"

    def test_to_dict(self):
        result = SandboxResult(exit_code=0, stdout="output", stderr="", duration_ms=100)
        d = result.to_dict()
        assert d["exit_code"] == 0
        assert d["stdout"] == "output"
        assert d["stderr"] == ""
        assert d["duration_ms"] == 100
        assert d["timed_out"] is False
        assert d["seccomp_killed"] is False
        assert d["success"] is True

    def test_to_dict_failed(self):
        result = SandboxResult(exit_code=1, stdout="", stderr="error", duration_ms=50)
        d = result.to_dict()
        assert d["success"] is False
        assert d["exit_code"] == 1

    def test_success_property_zero_exit(self):
        result = SandboxResult(exit_code=0, stdout="ok", stderr="", duration_ms=100)
        assert result.success is True

    def test_success_property_nonzero_exit(self):
        result = SandboxResult(exit_code=1, stdout="", stderr="error", duration_ms=100)
        assert result.success is False

    def test_success_property_timed_out(self):
        result = SandboxResult(exit_code=0, stdout="", stderr="timeout", duration_ms=30000, timed_out=True)
        assert result.success is False

    def test_success_property_seccomp_killed(self):
        result = SandboxResult(exit_code=0, stdout="", stderr="blocked syscall", duration_ms=5, seccomp_killed=True)
        assert result.success is False

    def test_is_clean_exit_zero(self):
        result = SandboxResult(exit_code=0, stdout="", stderr="", duration_ms=10)
        assert result.is_clean_exit is True

    def test_is_clean_exit_nonzero(self):
        result = SandboxResult(exit_code=2, stdout="", stderr="", duration_ms=10)
        assert result.is_clean_exit is False

    def test_is_clean_exit_ignores_timeout(self):
        result = SandboxResult(exit_code=0, stdout="", stderr="", duration_ms=30000, timed_out=True)
        assert result.is_clean_exit is True

    def test_has_output_with_content(self):
        result = SandboxResult(exit_code=0, stdout="hello", stderr="", duration_ms=10)
        assert result.has_output is True

    def test_has_output_empty(self):
        result = SandboxResult(exit_code=0, stdout="", stderr="", duration_ms=10)
        assert result.has_output is False

    def test_has_output_whitespace_only(self):
        result = SandboxResult(exit_code=0, stdout="\n", stderr="", duration_ms=10)
        assert result.has_output is False

    def test_has_errors_with_stderr(self):
        result = SandboxResult(exit_code=1, stdout="", stderr="error message", duration_ms=10)
        assert result.has_errors is True

    def test_has_errors_empty(self):
        result = SandboxResult(exit_code=0, stdout="ok", stderr="", duration_ms=10)
        assert result.has_errors is False

    def test_has_errors_whitespace_only(self):
        result = SandboxResult(exit_code=0, stdout="ok", stderr="\n", duration_ms=10)
        assert result.has_errors is False

    def test_total_output_bytes(self):
        result = SandboxResult(exit_code=0, stdout="hello", stderr="world", duration_ms=10)
        assert result.total_output_bytes == 10

    def test_total_output_bytes_empty(self):
        result = SandboxResult(exit_code=0, stdout="", stderr="", duration_ms=10)
        assert result.total_output_bytes == 0

    def test_duration_secs(self):
        result = SandboxResult(exit_code=0, stdout="", stderr="", duration_ms=1500)
        assert result.duration_secs == 1.5

    def test_duration_secs_zero(self):
        result = SandboxResult(exit_code=0, stdout="", stderr="", duration_ms=0)
        assert result.duration_secs == 0.0

    def test_repr_success(self):
        result = SandboxResult(exit_code=0, stdout="ok", stderr="", duration_ms=100)
        assert "ok" in repr(result)
        assert "100ms" in repr(result)

    def test_repr_failure(self):
        result = SandboxResult(exit_code=1, stdout="", stderr="err", duration_ms=50)
        assert "exit=1" in repr(result)

    def test_repr_timeout(self):
        result = SandboxResult(exit_code=124, stdout="", stderr="", duration_ms=30000, timed_out=True)
        assert "timeout" in repr(result)

    def test_repr_seccomp(self):
        result = SandboxResult(exit_code=159, stdout="", stderr="", duration_ms=5, seccomp_killed=True)
        assert "seccomp_killed" in repr(result)


class TestSandboxAPI:
    """Tests for SandboxAPI class."""

    @pytest.fixture
    def mock_tools(self):
        tools = Mock()
        tools.execute = AsyncMock()
        tools.run_shell = AsyncMock()
        tools.is_command_allowed = Mock()
        tools.is_sandbox_disabled = Mock()
        tools.get_config = Mock()
        return tools

    def _make_mock_output(self, exit_code=0, stdout="", stderr="",
                          duration_ms=100, timed_out=False, seccomp_killed=False):
        mock = Mock()
        mock.exit_code = exit_code
        mock.stdout = stdout
        mock.stderr = stderr
        mock.duration_ms = duration_ms
        mock.timed_out = timed_out
        mock.seccomp_killed = seccomp_killed
        return mock

    def test_init_stores_tools_reference(self, mock_tools):
        api = SandboxAPI(mock_tools)
        assert api._sandbox is mock_tools

    @pytest.mark.asyncio
    async def test_execute_success(self, mock_tools):
        mock_tools.execute.return_value = self._make_mock_output(
            exit_code=0, stdout="test passed", duration_ms=500
        )
        api = SandboxAPI(mock_tools)
        result = await api.execute("cargo", ["test", "--quiet"])
        assert isinstance(result, SandboxResult)
        assert result.exit_code == 0
        assert result.stdout == "test passed"
        assert result.success is True
        mock_tools.execute.assert_called_once_with("cargo", ["test", "--quiet"], None, None)

    @pytest.mark.asyncio
    async def test_execute_with_cwd(self, mock_tools):
        mock_tools.execute.return_value = self._make_mock_output()
        api = SandboxAPI(mock_tools)
        await api.execute("pytest", ["-q"], cwd="src/tests")
        mock_tools.execute.assert_called_once_with("pytest", ["-q"], "src/tests", None)

    @pytest.mark.asyncio
    async def test_execute_with_timeout(self, mock_tools):
        mock_tools.execute.return_value = self._make_mock_output()
        api = SandboxAPI(mock_tools)
        await api.execute("make", ["build"], timeout_ms=60000)
        mock_tools.execute.assert_called_once_with("make", ["build"], None, 60000)

    @pytest.mark.asyncio
    async def test_execute_with_all_params(self, mock_tools):
        mock_tools.execute.return_value = self._make_mock_output()
        api = SandboxAPI(mock_tools)
        await api.execute("npm", ["test"], cwd="frontend", timeout_ms=45000)
        mock_tools.execute.assert_called_once_with("npm", ["test"], "frontend", 45000)

    @pytest.mark.asyncio
    async def test_execute_empty_command_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="command cannot be empty"):
            await api.execute("", ["arg"])
        mock_tools.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_whitespace_command_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="command cannot be empty"):
            await api.execute("   ", ["arg"])
        mock_tools.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_none_args_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="args cannot be None"):
            await api.execute("cargo", None)
        mock_tools.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_empty_args_allowed(self, mock_tools):
        mock_tools.execute.return_value = self._make_mock_output()
        api = SandboxAPI(mock_tools)
        result = await api.execute("ls", [])
        assert result.success is True
        mock_tools.execute.assert_called_once_with("ls", [], None, None)

    @pytest.mark.asyncio
    async def test_execute_empty_cwd_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="cwd cannot be empty"):
            await api.execute("cargo", ["test"], cwd="")
        mock_tools.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_whitespace_cwd_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="cwd cannot be empty"):
            await api.execute("cargo", ["test"], cwd="   ")
        mock_tools.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_zero_timeout_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="timeout_ms must be positive"):
            await api.execute("cargo", ["test"], timeout_ms=0)
        mock_tools.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_negative_timeout_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="timeout_ms must be positive"):
            await api.execute("cargo", ["test"], timeout_ms=-1000)
        mock_tools.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_failure(self, mock_tools):
        mock_tools.execute.return_value = self._make_mock_output(
            exit_code=1, stderr="compilation error", duration_ms=200
        )
        api = SandboxAPI(mock_tools)
        result = await api.execute("cargo", ["build"])
        assert result.success is False
        assert result.exit_code == 1
        assert result.stderr == "compilation error"

    @pytest.mark.asyncio
    async def test_execute_timeout(self, mock_tools):
        mock_tools.execute.return_value = self._make_mock_output(
            exit_code=124, stderr="timed out", duration_ms=30000, timed_out=True
        )
        api = SandboxAPI(mock_tools)
        result = await api.execute("long-running", ["command"], timeout_ms=30000)
        assert result.success is False
        assert result.timed_out is True

    @pytest.mark.asyncio
    async def test_execute_seccomp_kill(self, mock_tools):
        mock_tools.execute.return_value = self._make_mock_output(
            exit_code=159, stderr="blocked syscall: mount", duration_ms=1, seccomp_killed=True,
        )
        api = SandboxAPI(mock_tools)
        result = await api.execute("malicious", ["command"])
        assert result.success is False
        assert result.seccomp_killed is True

    @pytest.mark.asyncio
    async def test_run_shell_success(self, mock_tools):
        mock_tools.run_shell.return_value = self._make_mock_output(
            exit_code=0, stdout="all tests passed", duration_ms=3000
        )
        api = SandboxAPI(mock_tools)
        result = await api.run_shell("cargo test --quiet 2>&1")
        assert isinstance(result, SandboxResult)
        assert result.exit_code == 0
        assert result.stdout == "all tests passed"
        assert result.success is True
        mock_tools.run_shell.assert_called_once_with("cargo test --quiet 2>&1", None, None)

    @pytest.mark.asyncio
    async def test_run_shell_with_cwd(self, mock_tools):
        mock_tools.run_shell.return_value = self._make_mock_output()
        api = SandboxAPI(mock_tools)
        await api.run_shell("pytest -q", cwd="tests")
        mock_tools.run_shell.assert_called_once_with("pytest -q", "tests", None)

    @pytest.mark.asyncio
    async def test_run_shell_with_timeout(self, mock_tools):
        mock_tools.run_shell.return_value = self._make_mock_output()
        api = SandboxAPI(mock_tools)
        await api.run_shell("make test", timeout_ms=120000)
        mock_tools.run_shell.assert_called_once_with("make test", None, 120000)

    @pytest.mark.asyncio
    async def test_run_shell_empty_command_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="shell_command cannot be empty"):
            await api.run_shell("")
        mock_tools.run_shell.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_shell_whitespace_command_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="shell_command cannot be empty"):
            await api.run_shell("   \n")
        mock_tools.run_shell.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_shell_empty_cwd_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="cwd cannot be empty"):
            await api.run_shell("echo test", cwd="")
        mock_tools.run_shell.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_shell_zero_timeout_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="timeout_ms must be positive"):
            await api.run_shell("echo test", timeout_ms=0)
        mock_tools.run_shell.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_shell_negative_timeout_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="timeout_ms must be positive"):
            await api.run_shell("echo test", timeout_ms=-500)
        mock_tools.run_shell.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_shell_failure(self, mock_tools):
        mock_tools.run_shell.return_value = self._make_mock_output(
            exit_code=2, stderr="command not found", duration_ms=10
        )
        api = SandboxAPI(mock_tools)
        result = await api.run_shell("nonexistent-command")
        assert result.success is False
        assert result.exit_code == 2
        assert result.stderr == "command not found"

    def test_is_command_allowed_true(self, mock_tools):
        mock_tools.is_command_allowed.return_value = True
        api = SandboxAPI(mock_tools)
        result = api.is_command_allowed("cargo")
        assert result is True
        mock_tools.is_command_allowed.assert_called_once_with("cargo")

    def test_is_command_allowed_false(self, mock_tools):
        mock_tools.is_command_allowed.return_value = False
        api = SandboxAPI(mock_tools)
        result = api.is_command_allowed("rm")
        assert result is False
        mock_tools.is_command_allowed.assert_called_once_with("rm")

    def test_is_command_allowed_empty_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="command cannot be empty"):
            api.is_command_allowed("")
        mock_tools.is_command_allowed.assert_not_called()

    def test_is_command_allowed_whitespace_raises_error(self, mock_tools):
        api = SandboxAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="command cannot be empty"):
            api.is_command_allowed("   ")
        mock_tools.is_command_allowed.assert_not_called()

    def test_is_disabled_false(self, mock_tools):
        mock_tools.is_sandbox_disabled.return_value = False
        api = SandboxAPI(mock_tools)
        result = api.is_disabled()
        assert result is False
        mock_tools.is_sandbox_disabled.assert_called_once()

    def test_is_disabled_true(self, mock_tools):
        mock_tools.is_sandbox_disabled.return_value = True
        api = SandboxAPI(mock_tools)
        result = api.is_disabled()
        assert result is True

    def test_is_disabled_no_method(self, mock_tools):
        del mock_tools.is_sandbox_disabled
        api = SandboxAPI(mock_tools)
        result = api.is_disabled()
        assert result is False

    def test_get_config(self, mock_tools):
        mock_tools.get_config.return_value = {
            "seccomp_enabled": True,
            "landlock_enabled": True,
            "network_disabled": True,
            "max_memory_mb": 2048,
            "max_processes": 64,
            "max_cpu_time_secs": 300,
            "default_timeout_ms": 30000,
            "workspace_only": True,
            "sandbox_disabled": False,
            "allow_unsafe_fallback": False,
        }
        api = SandboxAPI(mock_tools)
        config = api.get_config()
        assert config["seccomp_enabled"] is True
        assert config["landlock_enabled"] is True
        assert config["network_disabled"] is True
        assert config["max_memory_mb"] == 2048
        assert config["sandbox_disabled"] is False

    def test_get_config_no_method(self, mock_tools):
        del mock_tools.get_config
        api = SandboxAPI(mock_tools)
        config = api.get_config()
        assert config == {}


class TestSandboxAPIIntegration:
    """Integration tests for SandboxAPI with realistic scenarios."""

    @pytest.fixture
    def mock_tools(self):
        tools = Mock()
        tools.execute = AsyncMock()
        tools.run_shell = AsyncMock()
        tools.is_command_allowed = Mock()
        tools.is_sandbox_disabled = Mock()
        tools.get_config = Mock()
        return tools

    def _make_mock_output(self, **kwargs):
        mock = Mock()
        mock.exit_code = kwargs.get("exit_code", 0)
        mock.stdout = kwargs.get("stdout", "")
        mock.stderr = kwargs.get("stderr", "")
        mock.duration_ms = kwargs.get("duration_ms", 100)
        mock.timed_out = kwargs.get("timed_out", False)
        mock.seccomp_killed = kwargs.get("seccomp_killed", False)
        return mock

    @pytest.mark.asyncio
    async def test_full_test_workflow(self, mock_tools):
        mock_tools.is_command_allowed.return_value = True
        mock_tools.run_shell.return_value = self._make_mock_output(
            exit_code=0,
            stdout="running 5 tests\ntest auth ... ok\ntest api ... ok\n"
                   "test db ... ok\ntest cache ... ok\ntest search ... ok\n"
                   "test result: ok. 5 passed; 0 failed",
            duration_ms=2500,
        )
        api = SandboxAPI(mock_tools)

        allowed = api.is_command_allowed("cargo")
        assert allowed is True

        result = await api.run_shell("cargo test --quiet")
        assert isinstance(result, SandboxResult)
        assert result.success is True
        assert result.has_output is True
        assert result.has_errors is False
        assert "5 passed" in result.stdout
        assert result.duration_secs == 2.5
        assert result.total_output_bytes > 0

    @pytest.mark.asyncio
    async def test_compilation_failure_workflow(self, mock_tools):
        mock_tools.execute.return_value = self._make_mock_output(
            exit_code=101,
            stdout="",
            stderr="error[E0308]: mismatched types\n"
                   "  --> src/main.rs:10:5\n"
                   "   |\n"
                   "10 |     foo(42)\n"
                   "   |     ^^^ expected String, found integer\n"
                   "error: aborting due to previous error",
            duration_ms=1200,
        )
        api = SandboxAPI(mock_tools)
        result = await api.execute("cargo", ["build"])
        assert isinstance(result, SandboxResult)
        assert result.success is False
        assert result.exit_code == 101
        assert result.has_errors is True
        assert "mismatched types" in result.stderr
        assert result.is_clean_exit is False

    def test_seccomp_blocked_command(self, mock_tools):
        mock_tools.is_command_allowed.return_value = False
        api = SandboxAPI(mock_tools)
        allowed = api.is_command_allowed("sudo")
        assert allowed is False

    @pytest.mark.asyncio
    async def test_sandbox_disabled_workflow(self, mock_tools):
        mock_tools.is_sandbox_disabled.return_value = True
        mock_tools.run_shell.return_value = self._make_mock_output(
            exit_code=0, stdout="running without sandbox", duration_ms=100
        )
        api = SandboxAPI(mock_tools)

        disabled = api.is_disabled()
        assert disabled is True

        result = await api.run_shell("echo test")
        assert isinstance(result, SandboxResult)
        assert result.success is True

    @pytest.mark.asyncio
    async def test_timeout_handling(self, mock_tools):
        mock_tools.run_shell.return_value = self._make_mock_output(
            exit_code=124, stdout="", stderr="Command timed out after 30s",
            duration_ms=30000, timed_out=True,
        )
        api = SandboxAPI(mock_tools)
        result = await api.run_shell("sleep 60", timeout_ms=30000)
        assert isinstance(result, SandboxResult)
        assert result.success is False
        assert result.timed_out is True
        assert result.seccomp_killed is False
        assert result.duration_secs == 30.0

    @pytest.mark.asyncio
    async def test_config_introspection(self, mock_tools):
        mock_tools.get_config.return_value = {
            "seccomp_enabled": True,
            "landlock_enabled": True,
            "network_disabled": True,
            "max_memory_mb": 2048,
            "max_processes": 64,
            "max_cpu_time_secs": 300,
            "sandbox_disabled": False,
        }
        mock_tools.is_sandbox_disabled.return_value = False
        api = SandboxAPI(mock_tools)

        disabled = api.is_disabled()
        assert disabled is False

        config = api.get_config()
        assert config["seccomp_enabled"] is True
        assert config["network_disabled"] is True
        assert config["max_memory_mb"] == 2048
        assert config["sandbox_disabled"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
