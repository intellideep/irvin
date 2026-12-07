"""Irvin SDK exception hierarchy mapped from Rust PyO3 boundary.

This module provides a complete exception hierarchy for the Irvin SDK. When the
Rust binary extension is available, exceptions are imported directly from the
PyO3 boundary. When the extension is missing (development, CI/CD, or fallback
scenarios), pure Python exception classes are used instead.

All exceptions inherit from IrvinBaseError and provide metadata about error
category and retryability to support robust error handling in production code.
"""
from __future__ import annotations

try:
    from .irvin_core import (
        IrvinBaseError,
        IrvinConfigError,
        IrvinModelError,
        IrvinNetworkError,
        IrvinStorageError,
        IrvinInferenceError,
        IrvinLspError,
        IrvinGuardianError,
        IrvinLicenseError,
        IrvinSandboxError,
        IrvinProviderError,
        IrvinCompressionError,
        IrvinMemoryError,
        IrvinValidationError,
        IrvinRateLimitError,
        IrvinInternalError,
        IrvinNotInitializedError,
        IrvinFeatureDisabledError,
        IrvinTimeoutError,
        IrvinLlmError,
        IrvinSkillError,
        IrvinStreamError,
        IrvinSwarmError,
        IrvinGitHubError,
        IrvinGitHubAccessError,
        IrvinGitHubAuthError,
        IrvinGitHubRateLimitError,
    )
    _RUST_EXCEPTIONS_AVAILABLE = True
except ImportError:
    _RUST_EXCEPTIONS_AVAILABLE = False

    # Pure Python fallbacks used only when the Rust binary extension is missing.
    # These are intentionally defined inside the except block to avoid shadowing
    # the native PyO3 exceptions when the extension is available.

    class IrvinBaseError(Exception):
        """Base exception for all Irvin SDK errors."""

        @property
        def is_retryable(self) -> bool:
            """Determine if this error is transient and can be retried."""
            return False

        @property
        def category(self) -> str:
            """Return the error category for logging and metrics."""
            return "base"

    class IrvinConfigError(IrvinBaseError):
        """Configuration validation failure."""

        @property
        def category(self) -> str:
            return "config"

    class IrvinModelError(IrvinBaseError):
        """ONNX model loading or initialization failure."""

        @property
        def category(self) -> str:
            return "model"

    class IrvinNetworkError(IrvinBaseError):
        """Network connectivity or HTTP failure."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "network"

    class IrvinStorageError(IrvinBaseError):
        """Storage backend (Redis, SQLite, memory) failure."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "storage"

    class IrvinInferenceError(IrvinBaseError):
        """Runtime inference failure during model execution."""

        @property
        def category(self) -> str:
            return "inference"

    class IrvinLspError(IrvinBaseError):
        """Language Server Protocol communication failure."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "lsp"

    class IrvinGuardianError(IrvinBaseError):
        """Guardian rule enforcement violation."""

        @property
        def category(self) -> str:
            return "guardian"

    class IrvinLicenseError(IrvinBaseError):
        """License validation or activation failure."""

        @property
        def category(self) -> str:
            return "license"

    class IrvinSandboxError(IrvinBaseError):
        """Sandbox execution or security policy violation."""

        @property
        def category(self) -> str:
            return "sandbox"

    class IrvinProviderError(IrvinBaseError):
        """LLM provider API failure."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "provider"

    class IrvinCompressionError(IrvinBaseError):
        """Context compression pipeline failure."""

        @property
        def category(self) -> str:
            return "compression"

    class IrvinMemoryError(IrvinBaseError):
        """Memory indexer or engram store failure."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "memory"

    class IrvinValidationError(IrvinBaseError):
        """Input validation failure."""

        @property
        def category(self) -> str:
            return "validation"

    class IrvinRateLimitError(IrvinBaseError):
        """Rate limit exceeded."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "rate_limit"

    class IrvinInternalError(IrvinBaseError):
        """Unexpected internal error."""

        @property
        def category(self) -> str:
            return "internal"

    class IrvinNotInitializedError(IrvinBaseError):
        """Engine used before initialization."""

        @property
        def category(self) -> str:
            return "not_initialized"

    class IrvinFeatureDisabledError(IrvinBaseError):
        """Attempted to use a disabled or unlicensed feature."""

        @property
        def category(self) -> str:
            return "feature_disabled"

    class IrvinTimeoutError(IrvinBaseError):
        """Operation timed out."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "timeout"

    class IrvinLlmError(IrvinBaseError):
        """LLM chat or streaming failure."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "llm"

    class IrvinSkillError(IrvinBaseError):
        """Skill synthesis or recall failure."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "skill"

    class IrvinStreamError(IrvinBaseError):
        """Streaming response failure."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "stream"

    class IrvinSwarmError(IrvinBaseError):
        """Multi-agent swarm orchestration failure."""

        @property
        def category(self) -> str:
            return "swarm"

    class IrvinGitHubError(IrvinBaseError):
        """GitHub API failure."""

        @property
        def is_retryable(self) -> bool:
            return True

        @property
        def category(self) -> str:
            return "github"

    class IrvinGitHubAccessError(IrvinGitHubError):
        """GitHub repository access denied or not found."""

        @property
        def category(self) -> str:
            return "github_access"

    class IrvinGitHubAuthError(IrvinGitHubError):
        """GitHub authentication failure."""

        @property
        def category(self) -> str:
            return "github_auth"

    class IrvinGitHubRateLimitError(IrvinGitHubError):
        """GitHub API rate limit exceeded."""

        @property
        def category(self) -> str:
            return "github_rate_limit"


# Native PyO3 exceptions lack is_retryable and category properties.
# We inject them at import time so the contract is identical whether
# the Rust extension is loaded or the pure-Python fallbacks are in use.
_EXCEPTION_CONTRACT: dict[type, tuple[bool, str]] = {
    IrvinBaseError:            (False, "base"),
    IrvinConfigError:          (False, "config"),
    IrvinModelError:           (False, "model"),
    IrvinNetworkError:         (True,  "network"),
    IrvinStorageError:         (True,  "storage"),
    IrvinInferenceError:       (False, "inference"),
    IrvinLspError:             (True,  "lsp"),
    IrvinGuardianError:        (False, "guardian"),
    IrvinLicenseError:         (False, "license"),
    IrvinSandboxError:         (False, "sandbox"),
    IrvinProviderError:        (True,  "provider"),
    IrvinCompressionError:     (False, "compression"),
    IrvinMemoryError:          (True,  "memory"),
    IrvinValidationError:      (False, "validation"),
    IrvinRateLimitError:       (True,  "rate_limit"),
    IrvinInternalError:        (False, "internal"),
    IrvinNotInitializedError:  (False, "not_initialized"),
    IrvinFeatureDisabledError: (False, "feature_disabled"),
    IrvinTimeoutError:         (True,  "timeout"),
    IrvinLlmError:             (True,  "llm"),
    IrvinSkillError:           (True,  "skill"),
    IrvinStreamError:          (True,  "stream"),
    IrvinSwarmError:           (False, "swarm"),
    IrvinGitHubError:          (True,  "github"),
    IrvinGitHubAccessError:    (True,  "github_access"),
    IrvinGitHubAuthError:      (True,  "github_auth"),
    IrvinGitHubRateLimitError: (True,  "github_rate_limit"),
}

def _patch_exception_class(cls: type, retryable: bool, category: str) -> None:
    """Attach is_retryable and category properties to an exception class.
    Uses factories to capture values by argument, avoiding the late-binding
    closure trap where all lambdas would share the final loop variable.
    """
    # Use __dict__ to check if the property is defined on the class itself,
    # rather than inherited from a base class (which hasattr would find).
    if "is_retryable" in cls.__dict__ and "category" in cls.__dict__:
        return

    def _make_retryable_prop(value: bool) -> property:
        return property(lambda self: value)

    def _make_category_prop(value: str) -> property:
        return property(lambda self: value)

    cls.is_retryable = _make_retryable_prop(retryable)
    cls.category = _make_category_prop(category)

for _cls, (_retryable, _category) in _EXCEPTION_CONTRACT.items():
    _patch_exception_class(_cls, _retryable, _category)

def map_error(error: Exception, context: str = "operation") -> IrvinBaseError:
    """Map a generic exception to the appropriate Irvin exception type.

    The check order is critical: more specific subclasses (file errors,
    timeout) must be tested before the general OSError catch-all, because
    IOError is an alias of OSError in Python 3.
    """
    error_str = str(error).lower()

    # Timeout errors (TimeoutError is not an OSError, safe to check first)
    if isinstance(error, TimeoutError) or "timeout" in error_str:
        return IrvinTimeoutError(f"{context} timed out: {error}")

     # Connection and network errors must be checked BEFORE generic OSError/IOError
    # because ConnectionError is a subclass of OSError.
    if isinstance(error, ConnectionError) or any(
        keyword in error_str for keyword in ["connection", "network", "dns", "socket"]
    ):
        return IrvinNetworkError(f"{context} network error: {error}")

    # File and I/O errors. In Python 3, IOError is a direct alias for OSError.
    # Since we already filtered out ConnectionError and network keywords above,
    # it is now safe to catch IOError/OSError here as storage errors.
    if isinstance(error, (FileNotFoundError, PermissionError, IOError)):
        return IrvinStorageError(f"{context} storage error: {error}")

    # Validation errors
    if isinstance(error, (ValueError, TypeError)) or "invalid" in error_str:
        return IrvinValidationError(f"{context} validation error: {error}")

    # JSON and serialization errors
    if "json" in error_str or "serialize" in error_str or "deserialize" in error_str:
        return IrvinInternalError(f"{context} serialization error: {error}")

    # Default to internal error
    return IrvinInternalError(f"{context} failed: {error}")


__all__ = [
    "IrvinBaseError",
    "IrvinConfigError",
    "IrvinModelError",
    "IrvinNetworkError",
    "IrvinStorageError",
    "IrvinInferenceError",
    "IrvinLspError",
    "IrvinGuardianError",
    "IrvinLicenseError",
    "IrvinSandboxError",
    "IrvinProviderError",
    "IrvinCompressionError",
    "IrvinMemoryError",
    "IrvinValidationError",
    "IrvinRateLimitError",
    "IrvinInternalError",
    "IrvinNotInitializedError",
    "IrvinFeatureDisabledError",
    "IrvinTimeoutError",
    "IrvinLlmError",
    "IrvinSkillError",
    "IrvinStreamError",
    "IrvinSwarmError",
    "IrvinGitHubError",
    "IrvinGitHubAccessError",
    "IrvinGitHubAuthError",
    "IrvinGitHubRateLimitError",
    "map_error",
]
