"""Production tests for irvin.exceptions module."""
import pytest
from irvin.exceptions import (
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
    map_error,
)


class TestExceptionHierarchy:
    """Tests for exception class hierarchy."""

    def test_all_exceptions_inherit_from_base(self):
        """All Irvin exceptions must inherit from IrvinBaseError."""
        exceptions = [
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
        ]
        
        for exc_class in exceptions:
            assert issubclass(exc_class, IrvinBaseError)

    def test_github_exceptions_inherit_from_github_base(self):
        """GitHub-specific exceptions must inherit from IrvinGitHubError."""
        assert issubclass(IrvinGitHubAccessError, IrvinGitHubError)
        assert issubclass(IrvinGitHubAuthError, IrvinGitHubError)
        assert issubclass(IrvinGitHubRateLimitError, IrvinGitHubError)

    def test_github_exceptions_also_inherit_from_base(self):
        """GitHub exceptions must also inherit from IrvinBaseError."""
        assert issubclass(IrvinGitHubError, IrvinBaseError)
        assert issubclass(IrvinGitHubAccessError, IrvinBaseError)
        assert issubclass(IrvinGitHubAuthError, IrvinBaseError)
        assert issubclass(IrvinGitHubRateLimitError, IrvinBaseError)


class TestExceptionInstantiation:
    """Tests for exception instantiation."""

    def test_base_error_with_message(self):
        """IrvinBaseError can be instantiated with a message."""
        error = IrvinBaseError("test error")
        assert str(error) == "test error"

    def test_all_exceptions_accept_message(self):
        """All exception classes must accept a message argument."""
        exceptions = [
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
        ]
        
        for exc_class in exceptions:
            error = exc_class("test message")
            assert str(error) == "test message"
            assert isinstance(error, IrvinBaseError)


class TestRetryableProperty:
    """Tests for is_retryable property."""

    def test_base_error_not_retryable(self):
        """Base error is not retryable by default."""
        error = IrvinBaseError("test")
        assert error.is_retryable is False

    def test_network_error_is_retryable(self):
        """Network errors are retryable."""
        error = IrvinNetworkError("connection failed")
        assert error.is_retryable is True

    def test_timeout_error_is_retryable(self):
        """Timeout errors are retryable."""
        error = IrvinTimeoutError("operation timed out")
        assert error.is_retryable is True

    def test_rate_limit_error_is_retryable(self):
        """Rate limit errors are retryable."""
        error = IrvinRateLimitError("rate limit exceeded")
        assert error.is_retryable is True

    def test_storage_error_is_retryable(self):
        """Storage errors are retryable."""
        error = IrvinStorageError("database error")
        assert error.is_retryable is True

    def test_provider_error_is_retryable(self):
        """Provider errors are retryable."""
        error = IrvinProviderError("API error")
        assert error.is_retryable is True

    def test_llm_error_is_retryable(self):
        """LLM errors are retryable."""
        error = IrvinLlmError("generation failed")
        assert error.is_retryable is True

    def test_stream_error_is_retryable(self):
        """Stream errors are retryable."""
        error = IrvinStreamError("stream interrupted")
        assert error.is_retryable is True

    def test_lsp_error_is_retryable(self):
        """LSP errors are retryable."""
        error = IrvinLspError("LSP server crashed")
        assert error.is_retryable is True

    def test_memory_error_is_retryable(self):
        """Memory errors are retryable."""
        error = IrvinMemoryError("indexing failed")
        assert error.is_retryable is True

    def test_skill_error_is_retryable(self):
        """Skill errors are retryable."""
        error = IrvinSkillError("recall failed")
        assert error.is_retryable is True

    def test_github_error_is_retryable(self):
        """GitHub errors are retryable."""
        error = IrvinGitHubError("API error")
        assert error.is_retryable is True

    def test_config_error_not_retryable(self):
        """Configuration errors are not retryable."""
        error = IrvinConfigError("invalid config")
        assert error.is_retryable is False

    def test_validation_error_not_retryable(self):
        """Validation errors are not retryable."""
        error = IrvinValidationError("invalid input")
        assert error.is_retryable is False

    def test_license_error_not_retryable(self):
        """License errors are not retryable."""
        error = IrvinLicenseError("invalid license")
        assert error.is_retryable is False

    def test_guardian_error_not_retryable(self):
        """Guardian errors are not retryable."""
        error = IrvinGuardianError("rule violation")
        assert error.is_retryable is False

    def test_model_error_not_retryable(self):
        """Model errors are not retryable."""
        error = IrvinModelError("model corrupted")
        assert error.is_retryable is False

    def test_inference_error_not_retryable(self):
        """Inference errors are not retryable."""
        error = IrvinInferenceError("tensor mismatch")
        assert error.is_retryable is False

    def test_compression_error_not_retryable(self):
        """Compression errors are not retryable."""
        error = IrvinCompressionError("pipeline failed")
        assert error.is_retryable is False

    def test_sandbox_error_not_retryable(self):
        """Sandbox errors are not retryable."""
        error = IrvinSandboxError("security violation")
        assert error.is_retryable is False

    def test_internal_error_not_retryable(self):
        """Internal errors are not retryable."""
        error = IrvinInternalError("unexpected error")
        assert error.is_retryable is False

    def test_not_initialized_error_not_retryable(self):
        """Not initialized errors are not retryable."""
        error = IrvinNotInitializedError("engine not ready")
        assert error.is_retryable is False

    def test_feature_disabled_error_not_retryable(self):
        """Feature disabled errors are not retryable."""
        error = IrvinFeatureDisabledError("feature blocked")
        assert error.is_retryable is False

    def test_swarm_error_not_retryable(self):
        """Swarm errors are not retryable."""
        error = IrvinSwarmError("merge conflict")
        assert error.is_retryable is False


class TestCategoryProperty:
    """Tests for category property."""

    def test_base_error_category(self):
        """Base error has 'base' category."""
        error = IrvinBaseError("test")
        assert error.category == "base"

    def test_all_exceptions_have_category(self):
        """All exception classes must have a category property."""
        exceptions_with_categories = [
            (IrvinConfigError, "config"),
            (IrvinModelError, "model"),
            (IrvinNetworkError, "network"),
            (IrvinStorageError, "storage"),
            (IrvinInferenceError, "inference"),
            (IrvinLspError, "lsp"),
            (IrvinGuardianError, "guardian"),
            (IrvinLicenseError, "license"),
            (IrvinSandboxError, "sandbox"),
            (IrvinProviderError, "provider"),
            (IrvinCompressionError, "compression"),
            (IrvinMemoryError, "memory"),
            (IrvinValidationError, "validation"),
            (IrvinRateLimitError, "rate_limit"),
            (IrvinInternalError, "internal"),
            (IrvinNotInitializedError, "not_initialized"),
            (IrvinFeatureDisabledError, "feature_disabled"),
            (IrvinTimeoutError, "timeout"),
            (IrvinLlmError, "llm"),
            (IrvinSkillError, "skill"),
            (IrvinStreamError, "stream"),
            (IrvinSwarmError, "swarm"),
            (IrvinGitHubError, "github"),
            (IrvinGitHubAccessError, "github_access"),
            (IrvinGitHubAuthError, "github_auth"),
            (IrvinGitHubRateLimitError, "github_rate_limit"),
        ]
        
        for exc_class, expected_category in exceptions_with_categories:
            error = exc_class("test")
            assert error.category == expected_category


class TestMapError:
    """Tests for map_error helper function."""

    def test_map_timeout_error(self):
        """TimeoutError maps to IrvinTimeoutError."""
        original = TimeoutError("operation timed out")
        mapped = map_error(original, "test")
        
        assert isinstance(mapped, IrvinTimeoutError)
        assert "test" in str(mapped)
        assert "timed out" in str(mapped)

    def test_map_connection_error(self):
        """ConnectionError maps to IrvinNetworkError."""
        original = ConnectionError("connection refused")
        mapped = map_error(original, "api_call")
        
        assert isinstance(mapped, IrvinNetworkError)
        assert "api_call" in str(mapped)
        assert "network error" in str(mapped)

    def test_map_os_error_network(self):
        """OSError with network keywords maps to IrvinNetworkError."""
        original = OSError("network unreachable")
        mapped = map_error(original, "request")
        
        assert isinstance(mapped, IrvinNetworkError)
        assert "network error" in str(mapped)

    def test_map_value_error(self):
        """ValueError maps to IrvinValidationError."""
        original = ValueError("invalid parameter")
        mapped = map_error(original, "validation")
        
        assert isinstance(mapped, IrvinValidationError)
        assert "validation" in str(mapped)
        assert "validation error" in str(mapped)

    def test_map_type_error(self):
        """TypeError maps to IrvinValidationError."""
        original = TypeError("wrong type")
        mapped = map_error(original, "input")
        
        assert isinstance(mapped, IrvinValidationError)
        assert "validation error" in str(mapped)

    def test_map_file_not_found_error(self):
        """FileNotFoundError maps to IrvinStorageError."""
        original = FileNotFoundError("file not found")
        mapped = map_error(original, "read_file")
        
        assert isinstance(mapped, IrvinStorageError)
        assert "storage error" in str(mapped)

    def test_map_permission_error(self):
        """PermissionError maps to IrvinStorageError."""
        original = PermissionError("access denied")
        mapped = map_error(original, "write_file")
        
        assert isinstance(mapped, IrvinStorageError)
        assert "storage error" in str(mapped)

    def test_map_io_error(self):
        """IOError maps to IrvinStorageError."""
        original = IOError("disk full")
        mapped = map_error(original, "save")
        
        assert isinstance(mapped, IrvinStorageError)
        assert "storage error" in str(mapped)

    def test_map_json_error_by_message(self):
        """Exception with 'json' in message maps to IrvinInternalError."""
        original = Exception("JSON decode failed")
        mapped = map_error(original, "parse")
        
        assert isinstance(mapped, IrvinInternalError)
        assert "serialization error" in str(mapped)

    def test_map_serialize_error_by_message(self):
        """Exception with 'serialize' in message maps to IrvinInternalError."""
        original = Exception("failed to serialize")
        mapped = map_error(original, "convert")
        
        assert isinstance(mapped, IrvinInternalError)
        assert "serialization error" in str(mapped)

    def test_map_generic_error(self):
        """Generic exceptions map to IrvinInternalError."""
        original = Exception("something went wrong")
        mapped = map_error(original, "operation")
        
        assert isinstance(mapped, IrvinInternalError)
        assert "operation" in str(mapped)
        assert "failed" in str(mapped)

    def test_map_error_preserves_original_message(self):
        """map_error includes the original error message."""
        original = ValueError("specific validation issue")
        mapped = map_error(original, "context")
        
        assert "specific validation issue" in str(mapped)

    def test_map_error_with_context(self):
        """map_error includes context in the error message."""
        original = Exception("error")
        mapped = map_error(original, "my_operation")
        
        assert "my_operation" in str(mapped)

    def test_map_error_case_insensitive(self):
        """map_error performs case-insensitive matching."""
        original = Exception("TIMEOUT occurred")
        mapped = map_error(original, "test")
        
        assert isinstance(mapped, IrvinTimeoutError)

    def test_map_network_keyword_detection(self):
        """map_error detects network-related keywords."""
        keywords = ["connection", "network", "dns", "socket"]
        
        for keyword in keywords:
            original = Exception(f"error: {keyword} failed")
            mapped = map_error(original, "test")
            assert isinstance(mapped, IrvinNetworkError), f"Keyword '{keyword}' not detected"

    def test_map_invalid_keyword_detection(self):
        """map_error detects validation-related keywords."""
        original = Exception("invalid input provided")
        mapped = map_error(original, "validate")
        
        assert isinstance(mapped, IrvinValidationError)


class TestExceptionCatching:
    """Tests for exception catching patterns."""

    def test_catch_base_error_catches_all_irvin_errors(self):
        """Catching IrvinBaseError catches all Irvin exceptions."""
        exceptions_to_test = [
            IrvinConfigError("test"),
            IrvinNetworkError("test"),
            IrvinTimeoutError("test"),
            IrvinGitHubError("test"),
            IrvinGitHubAuthError("test"),
        ]
        
        for exc in exceptions_to_test:
            try:
                raise exc
            except IrvinBaseError:
                pass  # Should catch all
            else:
                pytest.fail(f"{type(exc).__name__} not caught by IrvinBaseError")

    def test_catch_github_error_catches_github_subclasses(self):
        """Catching IrvinGitHubError catches GitHub-specific exceptions."""
        github_exceptions = [
            IrvinGitHubError("test"),
            IrvinGitHubAccessError("test"),
            IrvinGitHubAuthError("test"),
            IrvinGitHubRateLimitError("test"),
        ]
        
        for exc in github_exceptions:
            try:
                raise exc
            except IrvinGitHubError:
                pass  # Should catch all GitHub errors
            else:
                pytest.fail(f"{type(exc).__name__} not caught by IrvinGitHubError")

    def test_specific_exception_not_caught_by_unrelated(self):
        """Specific exceptions are not caught by unrelated base classes."""
        try:
            raise IrvinConfigError("config issue")
        except IrvinNetworkError:
            pytest.fail("IrvinConfigError should not be caught by IrvinNetworkError")
        except IrvinBaseError:
            pass  # This is expected


class TestExceptionAttributes:
    """Tests for exception attributes and behavior."""

    def test_exception_can_be_raised_and_caught(self):
        """Exceptions can be raised and caught normally."""
        with pytest.raises(IrvinNetworkError):
            raise IrvinNetworkError("connection failed")

    def test_exception_preserves_traceback(self):
        """Exceptions preserve traceback information."""
        try:
            try:
                raise ValueError("original error")
            except ValueError as e:
                raise IrvinInternalError("wrapped error") from e
        except IrvinInternalError as caught:
            assert caught.__cause__ is not None
            assert isinstance(caught.__cause__, ValueError)

    def test_exception_message_accessible(self):
        """Exception message is accessible via str()."""
        error = IrvinStorageError("database connection failed")
        assert "database connection failed" in str(error)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])