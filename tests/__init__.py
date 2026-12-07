"""Tests for the irvin package public surface.

These tests verify the module level contract of irvin/__init__.py without
requiring the Rust binary extension to be compiled. They cover the
__all__ export list, the __getattr__ lazy loading hook, the require_rust
guard, and the exception hierarchy invariants. Run them in any
environment where the pure Python layer is importable, including CI
jobs that skip the maturin build step.
"""
from __future__ import annotations

import importlib
import sys
import types
from typing import Any

import pytest


@pytest.fixture
def irvin_module() -> types.ModuleType:
    """Return a fresh reference to the irvin package module."""
    return importlib.import_module("irvin")


class TestModuleMetadata:
    def test_version_is_semver_string(self, irvin_module: types.ModuleType) -> None:
        version = irvin_module.__version__
        assert isinstance(version, str)
        parts = version.split(".")
        assert len(parts) >= 3, "version must follow semver MAJOR.MINOR.PATCH"
        for part in parts[:3]:
            assert part.isdigit(), f"non-numeric semver component: {part!r}"

    def test_docstring_is_present_and_non_empty(
        self, irvin_module: types.ModuleType
    ) -> None:
        assert irvin_module.__doc__ is not None
        assert len(irvin_module.__doc__.strip()) > 100


class TestAllExports:
    def test_all_is_list_of_strings(self, irvin_module: types.ModuleType) -> None:
        assert isinstance(irvin_module.__all__, list)
        assert all(isinstance(name, str) for name in irvin_module.__all__)

    def test_all_contains_no_duplicates(self, irvin_module: types.ModuleType) -> None:
        seen: set[str] = set()
        duplicates: list[str] = []
        for name in irvin_module.__all__:
            if name in seen:
                duplicates.append(name)
            seen.add(name)
        assert duplicates == [], f"duplicate entries in __all__: {duplicates}"

    def test_every_all_entry_is_resolvable(
        self, irvin_module: types.ModuleType
    ) -> None:
        unresolvable: list[str] = []
        for name in irvin_module.__all__:
            try:
                getattr(irvin_module, name)
            except AttributeError:
                unresolvable.append(name)
        assert unresolvable == [], (
            f"__all__ declares names that are not importable: {unresolvable}"
        )

    def test_require_rust_and_version_are_exported(
        self, irvin_module: types.ModuleType
    ) -> None:
        assert "require_rust" in irvin_module.__all__
        assert "__version__" in irvin_module.__all__


class TestLazyGetattr:
    def test_unknown_attribute_raises_attribute_error(
        self, irvin_module: types.ModuleType
    ) -> None:
        with pytest.raises(AttributeError, match="has no attribute"):
            getattr(irvin_module, "this_symbol_does_not_exist_xyz")

    def test_irvin_session_resolves_through_getattr(
        self, irvin_module: types.ModuleType
    ) -> None:
        session_factory = irvin_module.irvin_session
        assert callable(session_factory)

    def test_irvin_session_class_resolves_through_getattr(
        self, irvin_module: types.ModuleType
    ) -> None:
        session_cls = irvin_module.IrvinSession
        assert isinstance(session_cls, type)


class TestRequireRust:
    def test_require_rust_is_callable(
        self, irvin_module: types.ModuleType
    ) -> None:
        assert callable(irvin_module.require_rust)

    def test_require_rust_when_extension_missing_raises_import_error(
        self, monkeypatch: pytest.MonkeyPatch, irvin_module: types.ModuleType
    ) -> None:
        monkeypatch.setattr(irvin_module, "_RUST_AVAILABLE", False)
        fake_error = ImportError("simulated missing extension")
        monkeypatch.setattr(irvin_module, "_IMPORT_ERROR", fake_error)
        with pytest.raises(ImportError, match="simulated missing extension"):
            irvin_module.require_rust()

    def test_require_rust_when_extension_present_is_noop(
        self, monkeypatch: pytest.MonkeyPatch, irvin_module: types.ModuleType
    ) -> None:
        monkeypatch.setattr(irvin_module, "_RUST_AVAILABLE", True)
        monkeypatch.setattr(irvin_module, "_IMPORT_ERROR", None)
        assert irvin_module.require_rust() is None


class TestExceptionHierarchy:
    @pytest.fixture
    def exception_classes(self, irvin_module: types.ModuleType) -> list[type]:
        names = [n for n in irvin_module.__all__ if n.startswith("Irvin") and n.endswith("Error")]
        return [getattr(irvin_module, n) for n in names]

    def test_every_exception_inherits_from_base(
        self, exception_classes: list[type], irvin_module: types.ModuleType
    ) -> None:
        base = irvin_module.IrvinBaseError
        for cls in exception_classes:
            assert issubclass(cls, base), (
                f"{cls.__name__} must inherit from IrvinBaseError"
            )

    def test_every_exception_inherits_from_builtin_exception(
        self, exception_classes: list[type]
    ) -> None:
        for cls in exception_classes:
            assert issubclass(cls, BaseException), (
                f"{cls.__name__} is not an Exception subclass"
            )

    def test_github_exceptions_inherit_from_github_base(
        self, irvin_module: types.ModuleType
    ) -> None:
        base = irvin_module.IrvinGitHubError
        for name in (
            "IrvinGitHubAccessError",
            "IrvinGitHubAuthError",
            "IrvinGitHubRateLimitError",
        ):
            cls = getattr(irvin_module, name)
            assert issubclass(cls, base), (
                f"{name} must inherit from IrvinGitHubError"
            )


class TestRustAvailabilityFlag:
    def test_rust_available_flag_is_boolean(
        self, irvin_module: types.ModuleType
    ) -> None:
        assert isinstance(irvin_module._RUST_AVAILABLE, bool)

    def test_import_error_is_set_when_rust_unavailable(
        self, irvin_module: types.ModuleType
    ) -> None:
        if not irvin_module._RUST_AVAILABLE:
            assert isinstance(irvin_module._IMPORT_ERROR, ImportError)
        else:
            assert irvin_module._IMPORT_ERROR is None
