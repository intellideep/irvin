"""Production tests for irvin.lsp module."""
import pytest
from unittest.mock import AsyncMock, Mock

from irvin.lsp import (
    FileOperationResult,
    LspAPI,
)
from irvin.exceptions import IrvinValidationError
from irvin.types import Diagnostic


class TestFileOperationResult:
    """Tests for FileOperationResult dataclass."""

    def test_from_ffi_success(self):
        """FileOperationResult can be created from successful FFI object."""
        mock_ffi = Mock()
        mock_ffi.success = True
        mock_ffi.file_path = "src/main.rs"
        mock_ffi.message = "Diff applied successfully"
        mock_ffi.lines_added = 10
        mock_ffi.lines_removed = 5
        mock_ffi.validation_errors = []

        result = FileOperationResult.from_ffi(mock_ffi)

        assert result.success is True
        assert result.file_path == "src/main.rs"
        assert result.message == "Diff applied successfully"
        assert result.lines_added == 10
        assert result.lines_removed == 5
        assert result.validation_errors == []

    def test_from_ffi_with_validation_errors(self):
        """FileOperationResult handles validation errors."""
        mock_ffi = Mock()
        mock_ffi.success = False
        mock_ffi.file_path = "src/lib.rs"
        mock_ffi.message = "Validation failed"
        mock_ffi.lines_added = 0
        mock_ffi.lines_removed = 0
        mock_ffi.validation_errors = [
            "LSP error: undefined variable at line 10",
            "Guardian violation: no-unwrap rule",
        ]

        result = FileOperationResult.from_ffi(mock_ffi)

        assert result.success is False
        assert len(result.validation_errors) == 2
        assert "LSP error" in result.validation_errors[0]
        assert "Guardian violation" in result.validation_errors[1]

    def test_to_dict(self):
        """FileOperationResult converts to dictionary correctly."""
        result = FileOperationResult(
            success=True,
            file_path="test.rs",
            message="Success",
            lines_added=5,
            lines_removed=3,
            validation_errors=[],
        )

        dict_result = result.to_dict()

        assert dict_result == {
            "success": True,
            "file_path": "test.rs",
            "message": "Success",
            "lines_added": 5,
            "lines_removed": 3,
            "validation_errors": [],
        }

    def test_has_validation_errors_property(self):
        """has_validation_errors property returns correct value."""
        result_no_errors = FileOperationResult(
            success=True,
            file_path="test.rs",
            message="OK",
            validation_errors=[],
        )
        result_with_errors = FileOperationResult(
            success=False,
            file_path="test.rs",
            message="Failed",
            validation_errors=["Error 1"],
        )

        assert result_no_errors.has_validation_errors is False
        assert result_with_errors.has_validation_errors is True

    def test_net_lines_changed_property(self):
        """net_lines_changed property calculates correctly."""
        result = FileOperationResult(
            success=True,
            file_path="test.rs",
            message="OK",
            lines_added=10,
            lines_removed=3,
        )

        assert result.net_lines_changed == 7

    def test_net_lines_changed_negative(self):
        """net_lines_changed property handles negative values."""
        result = FileOperationResult(
            success=True,
            file_path="test.rs",
            message="OK",
            lines_added=5,
            lines_removed=10,
        )

        assert result.net_lines_changed == -5


class TestLspAPI:
    """Tests for LspAPI class."""

    @pytest.fixture
    def mock_lsp_tools(self):
        """Create mock LspTools."""
        tools = Mock()
        tools.get_diagnostics = AsyncMock()
        tools.apply_diff = AsyncMock()
        tools.write_file = AsyncMock()
        tools.is_available = Mock()
        return tools

    def test_init_stores_tools_reference(self, mock_lsp_tools):
        """LspAPI stores reference to LspTools."""
        api = LspAPI(mock_lsp_tools)
        assert api._lsp is mock_lsp_tools

    # ── get_diagnostics ────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_get_diagnostics_success(self, mock_lsp_tools):
        """get_diagnostics returns list of Diagnostic instances."""
        mock_diag1 = Mock()
        mock_diag1.line = 10
        mock_diag1.column = 5
        mock_diag1.severity = "error"
        mock_diag1.message = "undefined variable"
        mock_diag1.source = "rustc"
        mock_diag1.code = "E0425"

        mock_diag2 = Mock()
        mock_diag2.line = 20
        mock_diag2.column = 0
        mock_diag2.severity = "warning"
        mock_diag2.message = "unused variable"
        mock_diag2.source = "rustc"
        mock_diag2.code = "W0001"

        mock_lsp_tools.get_diagnostics.return_value = [mock_diag1, mock_diag2]

        api = LspAPI(mock_lsp_tools)
        results = await api.get_diagnostics("src/main.rs")

        assert len(results) == 2
        assert all(isinstance(r, Diagnostic) for r in results)
        assert results[0].severity == "error"
        assert results[0].message == "undefined variable"
        assert results[1].severity == "warning"
        mock_lsp_tools.get_diagnostics.assert_called_once_with("src/main.rs")

    @pytest.mark.asyncio
    async def test_get_diagnostics_empty_result(self, mock_lsp_tools):
        """get_diagnostics returns empty list when no diagnostics."""
        mock_lsp_tools.get_diagnostics.return_value = []

        api = LspAPI(mock_lsp_tools)
        results = await api.get_diagnostics("src/clean.rs")

        assert results == []

    @pytest.mark.asyncio
    async def test_get_diagnostics_empty_file_raises_error(self, mock_lsp_tools):
        """get_diagnostics raises error on empty file."""
        api = LspAPI(mock_lsp_tools)

        with pytest.raises(IrvinValidationError, match="file cannot be empty"):
            await api.get_diagnostics("")

        mock_lsp_tools.get_diagnostics.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_diagnostics_whitespace_file_raises_error(self, mock_lsp_tools):
        """get_diagnostics raises error on whitespace-only file."""
        api = LspAPI(mock_lsp_tools)

        with pytest.raises(IrvinValidationError, match="file cannot be empty"):
            await api.get_diagnostics("   ")

        mock_lsp_tools.get_diagnostics.assert_not_called()

    # ── apply_diff ─────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_apply_diff_success(self, mock_lsp_tools):
        """apply_diff returns FileOperationResult with success status."""
        mock_result = Mock()
        mock_result.success = True
        mock_result.file_path = "src/main.rs"
        mock_result.message = "Diff applied successfully"
        mock_result.lines_added = 15
        mock_result.lines_removed = 5
        mock_result.validation_errors = []

        mock_lsp_tools.apply_diff.return_value = mock_result

        api = LspAPI(mock_lsp_tools)
        diff_text = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,3 +1,5 @@\n old\n+new1\n+new2\n"
        result = await api.apply_diff(diff_text)

        assert isinstance(result, FileOperationResult)
        assert result.success is True
        assert result.file_path == "src/main.rs"
        assert result.lines_added == 15
        assert result.lines_removed == 5
        assert result.has_validation_errors is False
        mock_lsp_tools.apply_diff.assert_called_once_with(diff_text)

    @pytest.mark.asyncio
    async def test_apply_diff_with_validation_errors(self, mock_lsp_tools):
        """apply_diff returns FileOperationResult with validation errors when diff is rejected."""
        mock_result = Mock()
        mock_result.success = False
        mock_result.file_path = "src/lib.rs"
        mock_result.message = "Validation failed"
        mock_result.lines_added = 0
        mock_result.lines_removed = 0
        mock_result.validation_errors = [
            "LSP error: undefined variable at line 10",
            "Guardian violation: no-unwrap rule",
        ]

        mock_lsp_tools.apply_diff.return_value = mock_result

        api = LspAPI(mock_lsp_tools)
        result = await api.apply_diff("--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ ...")

        assert isinstance(result, FileOperationResult)
        assert result.success is False
        assert len(result.validation_errors) == 2
        assert result.has_validation_errors is True

    @pytest.mark.asyncio
    async def test_apply_diff_empty_diff_raises_error(self, mock_lsp_tools):
        """apply_diff raises error on empty diff."""
        api = LspAPI(mock_lsp_tools)

        with pytest.raises(IrvinValidationError, match="diff_text cannot be empty"):
            await api.apply_diff("")

        mock_lsp_tools.apply_diff.assert_not_called()

    @pytest.mark.asyncio
    async def test_apply_diff_whitespace_diff_raises_error(self, mock_lsp_tools):
        """apply_diff raises error on whitespace-only diff."""
        api = LspAPI(mock_lsp_tools)

        with pytest.raises(IrvinValidationError, match="diff_text cannot be empty"):
            await api.apply_diff("   \n\n  ")

        mock_lsp_tools.apply_diff.assert_not_called()

    # ── write_file ─────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_write_file_success(self, mock_lsp_tools):
        """write_file returns dict on success."""
        mock_lsp_tools.write_file.return_value = {"success": True, "file_path": "src/main.rs"}

        api = LspAPI(mock_lsp_tools)
        result = await api.write_file("src/main.rs", "fn main() {}")

        assert result == {"success": True, "file_path": "src/main.rs"}
        mock_lsp_tools.write_file.assert_called_once_with("src/main.rs", "fn main() {}")

    @pytest.mark.asyncio
    async def test_write_file_handles_non_dict_response(self, mock_lsp_tools):
        """write_file wraps non-dict FFI responses in a raw key."""
        mock_lsp_tools.write_file.return_value = "success string"

        api = LspAPI(mock_lsp_tools)
        result = await api.write_file("src/main.rs", "content")

        assert result == {"raw": "success string"}

    @pytest.mark.asyncio
    async def test_write_file_empty_path_raises_error(self, mock_lsp_tools):
        """write_file raises error on empty file_path."""
        api = LspAPI(mock_lsp_tools)

        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.write_file("", "content")

        mock_lsp_tools.write_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_write_file_whitespace_path_raises_error(self, mock_lsp_tools):
        """write_file raises error on whitespace-only file_path."""
        api = LspAPI(mock_lsp_tools)

        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.write_file("   ", "content")

        mock_lsp_tools.write_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_write_file_path_traversal_raises_error(self, mock_lsp_tools):
        """write_file raises error on path traversal attempts."""
        api = LspAPI(mock_lsp_tools)

        with pytest.raises(IrvinValidationError, match="Path traversal not allowed"):
            await api.write_file("../etc/passwd", "malicious")

        mock_lsp_tools.write_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_write_file_path_traversal_in_middle_raises_error(self, mock_lsp_tools):
        """write_file raises error when '..' is in the middle of the path."""
        api = LspAPI(mock_lsp_tools)

        with pytest.raises(IrvinValidationError, match="Path traversal not allowed"):
            await api.write_file("src/../etc/passwd", "malicious")

        mock_lsp_tools.write_file.assert_not_called()

    # ── is_available ───────────────────────────────────────────────────

    def test_is_available_true(self, mock_lsp_tools):
        """is_available returns True when LSP is available."""
        mock_lsp_tools.is_available.return_value = True

        api = LspAPI(mock_lsp_tools)
        result = api.is_available()

        assert result is True
        mock_lsp_tools.is_available.assert_called_once()

    def test_is_available_false(self, mock_lsp_tools):
        """is_available returns False when LSP is not available."""
        mock_lsp_tools.is_available.return_value = False

        api = LspAPI(mock_lsp_tools)
        result = api.is_available()

        assert result is False

    def test_is_available_no_method(self, mock_lsp_tools):
        """is_available returns True when method not present on tools."""
        del mock_lsp_tools.is_available

        api = LspAPI(mock_lsp_tools)
        result = api.is_available()

        assert result is True


class TestLspAPIIntegration:
    """Integration tests for LspAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_get_diagnostics_and_apply_diff_workflow(self):
        """Test workflow: get diagnostics, apply diff, verify."""
        mock_tools = Mock()

        # Mock initial diagnostics (errors)
        mock_diag1 = Mock()
        mock_diag1.line = 10
        mock_diag1.column = 5
        mock_diag1.severity = "error"
        mock_diag1.message = "undefined variable"
        mock_diag1.source = "rustc"
        mock_diag1.code = "E0425"

        mock_tools.get_diagnostics = AsyncMock(return_value=[mock_diag1])

        # Mock successful diff application
        mock_result = Mock()
        mock_result.success = True
        mock_result.file_path = "src/main.rs"
        mock_result.message = "Diff applied successfully"
        mock_result.lines_added = 3
        mock_result.lines_removed = 1
        mock_result.validation_errors = []

        mock_tools.apply_diff = AsyncMock(return_value=mock_result)

        api = LspAPI(mock_tools)

        # Get initial diagnostics
        diagnostics = await api.get_diagnostics("src/main.rs")
        assert len(diagnostics) == 1
        assert diagnostics[0].is_error is True

        # Apply fix
        diff = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -10 +10,3 @@\n-undefined\n+let x = 5;\n+let y = x + 1;\n"
        result = await api.apply_diff(diff)

        assert result.success is True
        assert result.lines_added == 3
        assert result.lines_removed == 1
        assert result.has_validation_errors is False

    @pytest.mark.asyncio
    async def test_write_file_and_verify_with_diagnostics(self):
        """Test workflow: write file then check diagnostics."""
        mock_tools = Mock()

        mock_tools.write_file = AsyncMock(return_value={"success": True})
        mock_tools.get_diagnostics = AsyncMock(return_value=[])

        api = LspAPI(mock_tools)

        # Write new content
        write_result = await api.write_file("src/new_module.rs", "pub fn helper() {}")
        assert write_result["success"] is True

        # Verify no diagnostics
        diagnostics = await api.get_diagnostics("src/new_module.rs")
        assert len(diagnostics) == 0
