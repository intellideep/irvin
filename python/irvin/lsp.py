"""Language Server Protocol API for code intelligence and editing.

This module provides a high-level Python interface to Language Server Protocol
operations through the underlying Rust LspTools implementation. It supports
code navigation (find definition, find references), diagnostics retrieval,
and safe file editing with LSP validation and Guardian rule enforcement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from .exceptions import IrvinValidationError
from .types import CodeLocation, Diagnostic

if TYPE_CHECKING:
    from .irvin_core import LspTools


@dataclass
class FileOperationResult:
    """Result from a file operation with validation status.

    Contains the success flag, affected file path, human-readable message,
    line change counts, and any validation errors encountered during the
    LSP or Guardian validation pipeline.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    success: bool
    file_path: str
    message: str
    lines_added: int = 0
    lines_removed: int = 0
    validation_errors: list[str] = field(default_factory=list)

    @classmethod
    def from_ffi(cls, ffi_obj: Any) -> FileOperationResult:
        """Construct FileOperationResult from FFI object.

        The ffi_obj parameter is expected to have success, file_path, message,
        lines_added, lines_removed, and validation_errors attributes as
        exposed by the Rust PyO3 boundary.
        """
        return cls(
            success=ffi_obj.success,
            file_path=ffi_obj.file_path,
            message=ffi_obj.message,
            lines_added=ffi_obj.lines_added,
            lines_removed=ffi_obj.lines_removed,
            validation_errors=list(ffi_obj.validation_errors),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "success": self.success,
            "file_path": self.file_path,
            "message": self.message,
            "lines_added": self.lines_added,
            "lines_removed": self.lines_removed,
            "validation_errors": list(self.validation_errors),
        }

    @property
    def has_validation_errors(self) -> bool:
        """Check if the operation produced validation errors."""
        return len(self.validation_errors) > 0

    @property
    def net_lines_changed(self) -> int:
        """Calculate net line change (added - removed)."""
        return self.lines_added - self.lines_removed


class LspAPI:
    """High-level API for Language Server Protocol operations.

    This class wraps the underlying Rust LspTools implementation to provide
    Pythonic access to code navigation, diagnostics retrieval, and safe file
    editing with validation. All operations are performed asynchronously and
    return structured Python objects.

    Code navigation operations include finding symbol definitions and
    references across the entire codebase using LSP, Code Graph, or hybrid
    resolution strategies. Diagnostics operations retrieve compiler errors,
    warnings, and hints from language servers.

    File editing operations apply unified diffs with automatic validation
    through the LSP diagnostic pipeline and Guardian rule enforcement.
    Invalid edits are rejected before being applied to the filesystem.

    Use `.to_dict()` on any returned object if you need the raw dictionary form.
    """

    __slots__ = ("_lsp",)

    def __init__(self, lsp_tools: LspTools) -> None:
        """Initialize LspAPI with LspTools reference.

        The lsp_tools parameter provides access to the underlying Rust
        LSP implementation through the FFI boundary.
        """
        self._lsp = lsp_tools

    async def get_diagnostics(self, file: str) -> list[Diagnostic]:
        """Get LSP diagnostics for a file.

        Retrieves compiler errors, warnings, and hints from the language
        server for the specified file. Diagnostics include syntax errors,
        type mismatches, unused variables, and other code quality issues
        detected by the language server.

        Returns a list of Diagnostic objects. Returns an empty list if no
        diagnostics are found or if the language server is unavailable.
        Use .to_dict() on any result if you need the raw dictionary form.

        Raises IrvinValidationError if file parameter is empty.
        """
        if not file or not file.strip():
            raise IrvinValidationError("file cannot be empty")

        results = await self._lsp.get_diagnostics(file)
        return [Diagnostic.from_ffi(r) for r in results]

    async def apply_diff(self, diff_text: str) -> FileOperationResult:
        """Apply a unified diff to files with validation.

        Parses the unified diff text and applies the changes to the affected
        files. Before applying, the diff is validated through the LSP diagnostic
        pipeline to ensure no new compiler errors are introduced, and through
        the Guardian rule enforcement system to check for policy violations.

        If validation fails, the diff is rejected and no changes are applied
        to the filesystem. The validation_errors field in the result contains
        detailed information about why the diff was rejected.

        Returns a FileOperationResult object. Use .to_dict() on the result
        if you need the raw dictionary form.

        Raises IrvinValidationError if diff_text parameter is empty.
        """
        if not diff_text or not diff_text.strip():
            raise IrvinValidationError("diff_text cannot be empty")

        result = await self._lsp.apply_diff(diff_text)
        return FileOperationResult.from_ffi(result)

    async def write_file(self, file_path: str, content: str) -> dict[str, Any]:
        """Write a file with full WritePipeline validation (Guardian + LSP).

        Raises IrvinValidationError if file_path is empty or contains
        path traversal components.
        """
        if not file_path or not file_path.strip():
            raise IrvinValidationError("file_path cannot be empty")
        if ".." in file_path:
            raise IrvinValidationError(
                "Path traversal not allowed: '..' components are rejected"
            )

        result = await self._lsp.write_file(file_path, content)
        if isinstance(result, dict):
            return result
        return {"raw": result}

    def is_available(self) -> bool:
        """Check if the LSP subsystem is initialized and available.

        Returns True if the LSP pool has been initialized and can accept
        queries. Returns False if the LSP subsystem is disabled or failed
        to initialize.
        """
        if hasattr(self._lsp, "is_available"):
            return bool(self._lsp.is_available())
        return True
