"""License API for activation, status queries, and deactivation.

This module provides a high-level Python interface to the Irvin licensing
subsystem.

Three tiers are supported: Free (no license required), Pro (unlocks graph
analysis, speculative compression, parallel LSP, OTLP telemetry, and skill
synthesis), and Enterprise (unlimited premium requests and concurrent instances).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .exceptions import IrvinValidationError

if TYPE_CHECKING:
    from .irvin_core import LicenseTools


@dataclass
class LicenseStatus:
    """Current license status and tier information.

    Contains the active tier (free, pro, or enterprise), validity state,
    machine fingerprint, expiration date if applicable, licensee identity,
    and the list of enabled feature flags.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    tier: str = "free"
    is_valid: bool = False
    fingerprint: str = ""
    expires: str | None = None
    licensee: str | None = None
    features: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LicenseStatus:
        """Construct LicenseStatus from the FFI dictionary.

        Args:
            data: Dictionary returned by LicenseTools.status().

        Returns:
            Populated LicenseStatus instance with safe defaults for
            any missing fields.
        """
        return cls(
            tier=data.get("tier", "free"),
            is_valid=bool(data.get("is_valid", False)),
            fingerprint=data.get("fingerprint", ""),
            expires=data.get("expires"),
            licensee=data.get("licensee"),
            features=list(data.get("features", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation matching the FFI output format.
        """
        return {
            "tier": self.tier,
            "is_valid": self.is_valid,
            "fingerprint": self.fingerprint,
            "expires": self.expires,
            "licensee": self.licensee,
            "features": list(self.features),
        }

    @property
    def is_pro(self) -> bool:
        """Check if the license is active and at Pro tier or above.

        Returns True only when the license is valid and the tier is
        either pro or enterprise. A free tier license always returns
        False even if marked as valid.
        """
        return self.is_valid and self.tier in ("pro", "enterprise")

    @property
    def is_enterprise(self) -> bool:
        """Check if the license is active and at Enterprise tier.

        Returns True only when the license is valid and the tier is
        enterprise. This tier provides unlimited premium requests
        and up to 100 concurrent instances.
        """
        return self.is_valid and self.tier == "enterprise"

    @property
    def is_free(self) -> bool:
        """Check if running in free/freemium mode.

        Returns True when no valid license is active or the tier is
        explicitly free. Free mode limits premium requests to 200
        per day and restricts access to Pro-only features.
        """
        return not self.is_valid or self.tier == "free"

    def has_feature(self, feature: str) -> bool:
        """Check if a specific feature flag is enabled.

        The feature parameter is matched case-insensitively against
        the license's feature list. Common feature names include
        graph, skills, speculative, telemetry, and ab_testing.

        Args:
            feature: Feature flag name to check.

        Returns:
            True if the feature is present in the license, False otherwise.
        """
        normalized = feature.strip().lower()
        return any(f.lower() == normalized for f in self.features)


@dataclass
class LicenseActivationResult:
    """Result from a license activation attempt.

    Contains the success flag, the activated tier, expiration date,
    machine fingerprint the license is bound to, validity state,
    and the list of enabled feature flags.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    success: bool = False
    tier: str = "free"
    expires: str | None = None
    fingerprint: str = ""
    is_valid: bool = False
    features: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LicenseActivationResult:
        """Construct LicenseActivationResult from the FFI dictionary.

        Args:
            data: Dictionary returned by LicenseTools.activate().

        Returns:
            Populated LicenseActivationResult instance.
        """
        return cls(
            success=bool(data.get("success", False)),
            tier=data.get("tier", "free"),
            expires=data.get("expires"),
            fingerprint=data.get("fingerprint", ""),
            is_valid=bool(data.get("is_valid", False)),
            features=list(data.get("features", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation matching the FFI output format.
        """
        return {
            "success": self.success,
            "tier": self.tier,
            "expires": self.expires,
            "fingerprint": self.fingerprint,
            "is_valid": self.is_valid,
            "features": list(self.features),
        }


class LicenseAPI:
    """High-level API for license management operations.

    This class wraps the underlying Rust LicenseTools implementation to
    provide Pythonic access to license activation, status queries, and
    deactivation. All license operations are bound to the current machine's
    hardware fingerprint, meaning a license activated on one machine cannot
    be used on another.

    The license vault is encrypted at rest using AES-256-GCM with a key
    derived from the machine fingerprint, providing tamper detection and
    hardware binding in a single mechanism.

    Use `.to_dict()` on any returned object if you need the raw dictionary form.
    """

    __slots__ = ("_license",)

    def __init__(self, license_tools: LicenseTools) -> None:
        """Initialize LicenseAPI with engine tools reference.

        The license_tools parameter provides access to the underlying Rust
        license implementation through the FFI boundary.
        """
        self._license = license_tools

    def status(self) -> LicenseStatus:
        """Get the current license status as a typed LicenseStatus object.

        Queries the license vault and JWT verification system to determine
        the active tier, validity state, expiration date, machine fingerprint,
        and enabled feature flags.

        When no license is installed or the installed license is invalid
        (expired, hardware mismatch, or tampered vault), the returned
        object reflects the free tier with is_valid set to False.

        Returns a LicenseStatus with convenience properties like is_pro,
        is_enterprise, is_free, and has_feature(). Use .to_dict() if you
        need the raw dictionary form.
        """
        data = self._license.status()
        return LicenseStatus.from_dict(data)

    async def activate(self, key: str) -> LicenseActivationResult:
        """Activate a license key and store it in the encrypted vault.

        Verifies the JWT signature using the embedded RSA public key,
        validates that the hardware ID in the token matches the current
        machine fingerprint, checks the expiration date, and optionally
        verifies the purchase against the Gumroad API when an access
        token is configured.

        On successful activation, the license is written to the encrypted
        vault at ~/.irvin/license.vault (or /var/lib/irvin/license.vault
        inside Docker). The vault is protected by AES-256-GCM with a key
        derived from the machine fingerprint.

        The key parameter must be a non-empty JWT string. Empty or
        whitespace-only keys are rejected with IrvinValidationError
        before reaching the Rust layer.

        Returns a LicenseActivationResult. Raises IrvinLicenseError from
        the Rust layer when the key is invalid, expired, or bound to a
        different machine. Use .to_dict() if you need the raw dictionary form.
        """
        if not key or not key.strip():
            raise IrvinValidationError("license key cannot be empty")

        data = await self._license.activate(key)
        return LicenseActivationResult.from_dict(data)

    def deactivate(self) -> bool:
        """Deactivate the current license and destroy the vault.

        Removes the encrypted license vault from disk, effectively
        reverting the SDK to free/freemium mode. This operation is
        irreversible; a new license key must be activated to restore
        Pro or Enterprise features.

        Returns True if the vault was successfully destroyed or did
        not exist. Returns False if the destruction failed due to
        filesystem permissions or I/O errors.
        """
        return self._license.deactivate()

    def is_pro(self) -> bool:
        """Convenience check for whether the current license is Pro or above.

        Equivalent to calling status() and checking the is_pro
        property. Useful for feature gating in application code without
        manually inspecting the tier string.
        """
        return self.status().is_pro

    def has_feature(self, feature: str) -> bool:
        """Check if a specific feature is enabled in the current license.

        Combines a status query with feature flag lookup. Returns False
        when no license is active or when the requested feature is not
        in the license's feature list.

        Args:
            feature: Feature flag name (case-insensitive).

        Returns:
            True if the feature is enabled, False otherwise.
        """
        return self.status().has_feature(feature)
