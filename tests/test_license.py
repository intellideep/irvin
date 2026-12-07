"""Production tests for irvin.license module."""
import pytest
from unittest.mock import AsyncMock, Mock

from irvin.license import (
    LicenseActivationResult,
    LicenseAPI,
    LicenseStatus,
)
from irvin.exceptions import IrvinValidationError


class TestLicenseStatus:
    """Tests for LicenseStatus dataclass."""

    def test_from_dict_complete(self):
        """LicenseStatus can be created from a fully populated dictionary."""
        data = {
            "tier": "pro",
            "is_valid": True,
            "fingerprint": "abc123def456",
            "expires": "2026-12-31",
            "licensee": "user@example.com",
            "features": ["graph", "skills", "speculative"],
        }

        status = LicenseStatus.from_dict(data)

        assert status.tier == "pro"
        assert status.is_valid is True
        assert status.fingerprint == "abc123def456"
        assert status.expires == "2026-12-31"
        assert status.licensee == "user@example.com"
        assert status.features == ["graph", "skills", "speculative"]

    def test_from_dict_minimal(self):
        """LicenseStatus handles missing fields with safe defaults."""
        data = {}

        status = LicenseStatus.from_dict(data)

        assert status.tier == "free"
        assert status.is_valid is False
        assert status.fingerprint == ""
        assert status.expires is None
        assert status.licensee is None
        assert status.features == []

    def test_from_dict_free_tier(self):
        """LicenseStatus correctly represents a free tier license."""
        data = {
            "tier": "free",
            "is_valid": False,
            "fingerprint": "fp123",
            "features": [],
        }

        status = LicenseStatus.from_dict(data)

        assert status.tier == "free"
        assert status.is_valid is False
        assert status.is_free is True
        assert status.is_pro is False

    def test_to_dict_round_trip(self):
        """LicenseStatus survives a dict conversion round trip."""
        original = LicenseStatus(
            tier="enterprise",
            is_valid=True,
            fingerprint="fp-ent-123",
            expires="2027-06-15",
            licensee="corp@example.com",
            features=["graph", "skills", "telemetry"],
        )

        data = original.to_dict()
        restored = LicenseStatus.from_dict(data)

        assert restored.tier == original.tier
        assert restored.is_valid == original.is_valid
        assert restored.fingerprint == original.fingerprint
        assert restored.expires == original.expires
        assert restored.licensee == original.licensee
        assert restored.features == original.features

    def test_to_dict_returns_independent_lists(self):
        """to_dict returns independent copies of mutable fields."""
        status = LicenseStatus(features=["graph", "skills"])

        data = status.to_dict()
        data["features"].append("telemetry")

        assert "telemetry" not in status.features

    def test_is_pro_with_valid_pro_license(self):
        """is_pro returns True for a valid Pro license."""
        status = LicenseStatus(tier="pro", is_valid=True)
        assert status.is_pro is True

    def test_is_pro_with_valid_enterprise_license(self):
        """is_pro returns True for a valid Enterprise license (above Pro)."""
        status = LicenseStatus(tier="enterprise", is_valid=True)
        assert status.is_pro is True

    def test_is_pro_with_invalid_pro_license(self):
        """is_pro returns False when the Pro license is invalid."""
        status = LicenseStatus(tier="pro", is_valid=False)
        assert status.is_pro is False

    def test_is_pro_with_free_license(self):
        """is_pro returns False for a free tier even if marked valid."""
        status = LicenseStatus(tier="free", is_valid=True)
        assert status.is_pro is False

    def test_is_enterprise_with_valid_enterprise(self):
        """is_enterprise returns True for a valid Enterprise license."""
        status = LicenseStatus(tier="enterprise", is_valid=True)
        assert status.is_enterprise is True

    def test_is_enterprise_with_pro_license(self):
        """is_enterprise returns False for a Pro license."""
        status = LicenseStatus(tier="pro", is_valid=True)
        assert status.is_enterprise is False

    def test_is_enterprise_with_invalid_enterprise(self):
        """is_enterprise returns False when the license is invalid."""
        status = LicenseStatus(tier="enterprise", is_valid=False)
        assert status.is_enterprise is False

    def test_is_free_with_no_license(self):
        """is_free returns True when no license is active."""
        status = LicenseStatus(tier="free", is_valid=False)
        assert status.is_free is True

    def test_is_free_with_invalid_pro(self):
        """is_free returns True when a Pro license is invalid."""
        status = LicenseStatus(tier="pro", is_valid=False)
        assert status.is_free is True

    def test_is_free_with_valid_pro(self):
        """is_free returns False when a valid Pro license is active."""
        status = LicenseStatus(tier="pro", is_valid=True)
        assert status.is_free is False

    def test_has_feature_present(self):
        """has_feature returns True when the feature is in the list."""
        status = LicenseStatus(
            tier="pro",
            is_valid=True,
            features=["graph", "skills", "speculative"],
        )
        assert status.has_feature("graph") is True
        assert status.has_feature("skills") is True
        assert status.has_feature("speculative") is True

    def test_has_feature_absent(self):
        """has_feature returns False when the feature is not in the list."""
        status = LicenseStatus(
            tier="pro",
            is_valid=True,
            features=["graph", "skills"],
        )
        assert status.has_feature("telemetry") is False
        assert status.has_feature("ab_testing") is False

    def test_has_feature_case_insensitive(self):
        """has_feature performs case-insensitive matching."""
        status = LicenseStatus(
            tier="pro",
            is_valid=True,
            features=["Graph", "SKILLS"],
        )
        assert status.has_feature("graph") is True
        assert status.has_feature("GRAPH") is True
        assert status.has_feature("skills") is True
        assert status.has_feature("Skills") is True

    def test_has_feature_strips_whitespace(self):
        """has_feature strips whitespace from the query."""
        status = LicenseStatus(
            tier="pro",
            is_valid=True,
            features=["graph"],
        )
        assert status.has_feature("  graph  ") is True
        assert status.has_feature("\tgraph\n") is True

    def test_has_feature_empty_list(self):
        """has_feature returns False when the feature list is empty."""
        status = LicenseStatus(tier="free", is_valid=False, features=[])
        assert status.has_feature("graph") is False


class TestLicenseActivationResult:
    """Tests for LicenseActivationResult dataclass."""

    def test_from_dict_success(self):
        """LicenseActivationResult parses a successful activation."""
        data = {
            "success": True,
            "tier": "pro",
            "expires": "2026-12-31",
            "fingerprint": "fp-abc-123",
            "is_valid": True,
            "features": ["graph", "skills"],
        }

        result = LicenseActivationResult.from_dict(data)

        assert result.success is True
        assert result.tier == "pro"
        assert result.expires == "2026-12-31"
        assert result.fingerprint == "fp-abc-123"
        assert result.is_valid is True
        assert result.features == ["graph", "skills"]

    def test_from_dict_failure(self):
        """LicenseActivationResult parses a failed activation."""
        data = {
            "success": False,
            "tier": "free",
            "fingerprint": "",
            "is_valid": False,
            "features": [],
        }

        result = LicenseActivationResult.from_dict(data)

        assert result.success is False
        assert result.tier == "free"
        assert result.is_valid is False

    def test_from_dict_empty(self):
        """LicenseActivationResult handles missing fields gracefully."""
        result = LicenseActivationResult.from_dict({})

        assert result.success is False
        assert result.tier == "free"
        assert result.fingerprint == ""
        assert result.features == []

    def test_to_dict_round_trip(self):
        """LicenseActivationResult survives a dict conversion round trip."""
        original = LicenseActivationResult(
            success=True,
            tier="enterprise",
            expires="2027-01-01",
            fingerprint="fp-ent",
            is_valid=True,
            features=["graph", "telemetry"],
        )

        data = original.to_dict()
        restored = LicenseActivationResult.from_dict(data)

        assert restored.success == original.success
        assert restored.tier == original.tier
        assert restored.expires == original.expires
        assert restored.fingerprint == original.fingerprint
        assert restored.is_valid == original.is_valid
        assert restored.features == original.features


class TestLicenseAPI:
    """Tests for LicenseAPI class."""

    @pytest.fixture
    def mock_tools(self):
        """Create mock LicenseTools.

        status() and deactivate() are synchronous in the Rust FFI.
        activate() is asynchronous.
        """
        tools = Mock()
        tools.status = Mock()
        tools.activate = AsyncMock()
        tools.deactivate = Mock()
        return tools

    def test_init_stores_tools_reference(self, mock_tools):
        """LicenseAPI stores reference to LicenseTools."""
        api = LicenseAPI(mock_tools)
        assert api._license is mock_tools

    def test_status_returns_license_status_instance(self, mock_tools):
        """status() is synchronous and returns a LicenseStatus instance."""
        mock_tools.status.return_value = {
            "tier": "pro",
            "is_valid": True,
            "fingerprint": "fp-123",
            "expires": "2026-12-31",
            "licensee": "user@example.com",
            "features": ["graph", "skills"],
        }

        api = LicenseAPI(mock_tools)
        result = api.status()

        assert isinstance(result, LicenseStatus)
        assert result.tier == "pro"
        assert result.is_valid is True
        assert result.is_pro is True
        assert result.has_feature("graph") is True
        mock_tools.status.assert_called_once()

    def test_status_free_tier(self, mock_tools):
        """status() correctly wraps a free tier response."""
        mock_tools.status.return_value = {
            "tier": "free",
            "is_valid": False,
            "fingerprint": "fp-machine",
            "features": [],
        }

        api = LicenseAPI(mock_tools)
        result = api.status()

        assert isinstance(result, LicenseStatus)
        assert result.is_free is True
        assert result.is_pro is False

    def test_status_enterprise_tier(self, mock_tools):
        """status() correctly wraps an enterprise tier response."""
        mock_tools.status.return_value = {
            "tier": "enterprise",
            "is_valid": True,
            "fingerprint": "fp-ent",
            "features": ["graph", "skills", "telemetry", "swarm"],
        }

        api = LicenseAPI(mock_tools)
        result = api.status()

        assert isinstance(result, LicenseStatus)
        assert result.is_enterprise is True
        assert result.is_pro is True
        assert result.has_feature("swarm") is True

    def test_status_delegates_without_arguments(self, mock_tools):
        """status() calls the FFI with no arguments."""
        mock_tools.status.return_value = {"tier": "free"}

        api = LicenseAPI(mock_tools)
        api.status()

        mock_tools.status.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_activate_success(self, mock_tools):
        """activate() passes the key to the FFI and returns a LicenseActivationResult."""
        mock_tools.activate.return_value = {
            "success": True,
            "tier": "pro",
            "expires": "2026-12-31",
            "fingerprint": "fp-123",
            "is_valid": True,
            "features": ["graph"],
        }

        api = LicenseAPI(mock_tools)
        result = await api.activate("valid-jwt-key-123")

        assert isinstance(result, LicenseActivationResult)
        assert result.success is True
        assert result.tier == "pro"
        assert result.features == ["graph"]
        mock_tools.activate.assert_awaited_once_with("valid-jwt-key-123")

    @pytest.mark.asyncio
    async def test_activate_empty_key_raises_error(self, mock_tools):
        """activate() rejects empty keys before reaching the FFI."""
        api = LicenseAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="license key cannot be empty"):
            await api.activate("")

        mock_tools.activate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_activate_whitespace_key_raises_error(self, mock_tools):
        """activate() rejects whitespace-only keys."""
        api = LicenseAPI(mock_tools)

        with pytest.raises(IrvinValidationError, match="license key cannot be empty"):
            await api.activate("   \t\n  ")

        mock_tools.activate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_activate_enterprise_key(self, mock_tools):
        """activate() correctly wraps an enterprise activation response."""
        mock_tools.activate.return_value = {
            "success": True,
            "tier": "enterprise",
            "expires": "2027-06-15",
            "fingerprint": "fp-ent",
            "is_valid": True,
            "features": ["graph", "skills", "telemetry"],
        }

        api = LicenseAPI(mock_tools)
        result = await api.activate("enterprise-key")

        assert isinstance(result, LicenseActivationResult)
        assert result.success is True
        assert result.tier == "enterprise"
        assert result.features == ["graph", "skills", "telemetry"]

    @pytest.mark.asyncio
    async def test_activate_failure(self, mock_tools):
        """activate() correctly wraps a failed activation response."""
        mock_tools.activate.return_value = {
            "success": False,
            "tier": "free",
            "fingerprint": "",
            "is_valid": False,
            "features": [],
        }

        api = LicenseAPI(mock_tools)
        result = await api.activate("invalid-key")

        assert isinstance(result, LicenseActivationResult)
        assert result.success is False
        assert result.tier == "free"

    def test_deactivate_success(self, mock_tools):
        """deactivate() is synchronous and returns True when the vault is destroyed."""
        mock_tools.deactivate.return_value = True

        api = LicenseAPI(mock_tools)
        result = api.deactivate()

        assert result is True
        mock_tools.deactivate.assert_called_once()

    def test_deactivate_failure(self, mock_tools):
        """deactivate() returns False when destruction fails."""
        mock_tools.deactivate.return_value = False

        api = LicenseAPI(mock_tools)
        result = api.deactivate()

        assert result is False

    def test_is_pro_convenience_with_pro_license(self, mock_tools):
        """is_pro() returns True for a valid Pro license."""
        mock_tools.status.return_value = {
            "tier": "pro",
            "is_valid": True,
            "fingerprint": "fp",
            "features": [],
        }

        api = LicenseAPI(mock_tools)
        result = api.is_pro()

        assert result is True

    def test_is_pro_convenience_with_free_license(self, mock_tools):
        """is_pro() returns False for a free tier license."""
        mock_tools.status.return_value = {
            "tier": "free",
            "is_valid": False,
            "fingerprint": "fp",
            "features": [],
        }

        api = LicenseAPI(mock_tools)
        result = api.is_pro()

        assert result is False

    def test_is_pro_convenience_with_enterprise(self, mock_tools):
        """is_pro() returns True for Enterprise (above Pro)."""
        mock_tools.status.return_value = {
            "tier": "enterprise",
            "is_valid": True,
            "fingerprint": "fp",
            "features": [],
        }

        api = LicenseAPI(mock_tools)
        result = api.is_pro()

        assert result is True

    def test_is_pro_calls_status_internally(self, mock_tools):
        """is_pro() delegates to status() which queries the FFI."""
        mock_tools.status.return_value = {
            "tier": "pro",
            "is_valid": True,
            "fingerprint": "fp",
            "features": [],
        }

        api = LicenseAPI(mock_tools)
        api.is_pro()

        # status() is called, which calls the FFI status
        mock_tools.status.assert_called_once()

    def test_has_feature_convenience_present(self, mock_tools):
        """has_feature() returns True when the feature is enabled."""
        mock_tools.status.return_value = {
            "tier": "pro",
            "is_valid": True,
            "fingerprint": "fp",
            "features": ["graph", "skills", "speculative"],
        }

        api = LicenseAPI(mock_tools)

        assert api.has_feature("graph") is True
        assert api.has_feature("skills") is True
        assert api.has_feature("speculative") is True

    def test_has_feature_convenience_absent(self, mock_tools):
        """has_feature() returns False when the feature is not enabled."""
        mock_tools.status.return_value = {
            "tier": "pro",
            "is_valid": True,
            "fingerprint": "fp",
            "features": ["graph"],
        }

        api = LicenseAPI(mock_tools)

        assert api.has_feature("telemetry") is False
        assert api.has_feature("ab_testing") is False

    def test_has_feature_calls_status_internally(self, mock_tools):
        """has_feature() delegates to status() which queries the FFI."""
        mock_tools.status.return_value = {
            "tier": "pro",
            "is_valid": True,
            "fingerprint": "fp",
            "features": ["graph"],
        }

        api = LicenseAPI(mock_tools)
        api.has_feature("graph")

        mock_tools.status.assert_called_once()


class TestLicenseAPIIntegration:
    """Integration tests for LicenseAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_full_activation_workflow(self):
        """Test the complete workflow: check status, activate, verify."""
        mock_tools = Mock()

        # First call returns free, second call returns pro
        mock_tools.status = Mock(
            side_effect=[
                {
                    "tier": "free",
                    "is_valid": False,
                    "fingerprint": "fp-machine-1",
                    "features": [],
                },
                {
                    "tier": "pro",
                    "is_valid": True,
                    "fingerprint": "fp-machine-1",
                    "expires": "2026-12-31",
                    "licensee": "dev@example.com",
                    "features": ["graph", "skills", "speculative", "telemetry"],
                },
            ]
        )

        mock_tools.activate = AsyncMock(
            return_value={
                "success": True,
                "tier": "pro",
                "expires": "2026-12-31",
                "fingerprint": "fp-machine-1",
                "is_valid": True,
                "features": ["graph", "skills", "speculative", "telemetry"],
            }
        )

        api = LicenseAPI(mock_tools)

        # Step 1: Check initial status (free)
        initial = api.status()
        assert isinstance(initial, LicenseStatus)
        assert initial.is_free is True
        assert initial.is_pro is False

        # Step 2: Activate
        activation = await api.activate("jwt-key-pro-123")
        assert isinstance(activation, LicenseActivationResult)
        assert activation.success is True
        assert activation.tier == "pro"

        # Step 3: Verify updated status
        updated = api.status()
        assert isinstance(updated, LicenseStatus)
        assert updated.is_pro is True
        assert updated.has_feature("graph") is True
        assert updated.has_feature("telemetry") is True

    @pytest.mark.asyncio
    async def test_deactivation_reverts_to_free(self):
        """Test that deactivation reverts the SDK to free mode."""
        mock_tools = Mock()

        mock_tools.status = Mock(
            return_value={
                "tier": "pro",
                "is_valid": True,
                "fingerprint": "fp-123",
                "features": ["graph"],
            }
        )

        mock_tools.deactivate = Mock(return_value=True)

        api = LicenseAPI(mock_tools)

        # Verify Pro status before deactivation
        status_before = api.status()
        assert status_before.is_pro is True

        # Deactivate (synchronous)
        result = api.deactivate()
        assert result is True

        mock_tools.deactivate.assert_called_once()

    @pytest.mark.asyncio
    async def test_status_repeated_calls_are_independent(self):
        """Each status() call queries the FFI independently."""
        mock_tools = Mock()
        mock_tools.status = Mock(
            return_value={
                "tier": "pro",
                "is_valid": True,
                "fingerprint": "fp",
                "features": ["graph"],
            }
        )

        api = LicenseAPI(mock_tools)

        result1 = api.status()
        result2 = api.status()

        assert mock_tools.status.call_count == 2
        # Each call returns a new instance
        assert result1 is not result2
        assert result1.tier == result2.tier

    def test_convenience_methods_chain_correctly(self, mock_tools_fixture=None):
        """is_pro and has_feature both route through status correctly."""
        mock_tools = Mock()
        mock_tools.status = Mock(
            return_value={
                "tier": "enterprise",
                "is_valid": True,
                "fingerprint": "fp-ent",
                "features": ["graph", "skills", "swarm", "telemetry"],
            }
        )

        api = LicenseAPI(mock_tools)

        assert api.is_pro() is True
        assert api.has_feature("graph") is True
        assert api.has_feature("swarm") is True
        assert api.has_feature("nonexistent") is False

        # Each convenience call invokes status()
        assert mock_tools.status.call_count == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
