# License

The license system gates premium features using offline JWT verification with hardware fingerprinting. Each license is cryptographically bound to your machine's identifiers, preventing unauthorized copying.

Three tiers are available. Free requires no license. Pro unlocks graph analysis, speculative compression, parallel LSP, OTLP telemetry, and skill synthesis. Enterprise provides unlimited premium requests and up to 100 concurrent instances.

## Quickstart

Check your current tier, activate a Pro license, and gate a feature in your code.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # 1. Check current status
        status = session.license.status()
        print(f"Current tier: {status.tier}")

        # 2. Activate a Pro license (one-time per machine)
        result = await session.license.activate("YOUR_LICENSE_KEY")
        if result.success:
            print(f"Activated: {result.tier} tier")

        # 3. Gate premium features
        if session.license.has_feature("graph"):
            nodes = await session.graph.query(seeds=["main"], depth=2)
            print(f"Graph has {len(nodes)} nodes")

asyncio.run(main())
```

The first activation writes an encrypted vault to `~/.irvin/license.vault`. Subsequent sessions read it automatically. No network calls are needed after activation.

## License tiers

| Tier | Cost | Features |
| :--- | :--- | :--- |
| **Free** | $0 | Core engine, single LSP, basic memory, 200 premium requests/day |
| **Pro** | One-time or subscription | Code graph, parallel LSP, speculative compression, OTLP telemetry, skill synthesis, unlimited premium requests |
| **Enterprise** | Custom | Everything in Pro plus 100 concurrent instances and priority support |

## Hardware binding

Every license is cryptographically tied to a machine fingerprint computed from hardware identifiers. A key activated on one machine will not work on another.

```python
async with irvin_session() as session:
    status = session.license.status()
    print(f"Machine fingerprint: {status.fingerprint[:32]}...")
```

If you move your workspace to a different machine, deactivate the license first and reactivate with the same key on the new machine.

## Checking license status

```python
async with irvin_session() as session:
    status = session.license.status()

    if status.is_pro:
        print("Pro features unlocked")
    elif status.is_enterprise:
        print("Enterprise tier active")
    else:
        print("Running in free mode")

    print(f"Expires: {status.expires or 'never'}")
    print(f"Licensee: {status.licensee or 'anonymous'}")
```

### LicenseStatus fields

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `tier` | `str` | Active tier: `"free"`, `"pro"`, or `"enterprise"`. |
| `is_valid` | `bool` | Whether the license passed all verification checks. |
| `fingerprint` | `str` | SHA-256 hash of the machine hardware identifiers. |
| `expires` | `str` or `None` | Expiration date, or `None` for perpetual licenses. |
| `licensee` | `str` or `None` | Identity of the license holder. |
| `features` | `list[str]` | Feature flags enabled by this license. |

### Convenience properties

| Property | Returns |
| :--- | :--- |
| `is_pro` | `True` when valid and tier is Pro or Enterprise |
| `is_enterprise` | `True` when valid and tier is Enterprise |
| `is_free` | `True` when no valid license is active |
| `has_feature(name)` | Case-insensitive check for a feature flag |

## Feature gates

Feature flags control which premium subsystems are available. Common flags include `graph`, `skills`, `speculative`, `telemetry`, and `ab_testing`.

```python
async with irvin_session() as session:
    if session.license.has_feature("skills"):
        # Skill synthesis is available
        await session.skills.synthesize(
            user_prompt="Refactor auth module",
            action_summary="Extracted JWT validation into its own module"
        )
    else:
        print("Upgrade to Pro to enable skill synthesis")
```

> 🟡 **Warning:** Calling a Pro-only API (like `skills.synthesize` or `swarm.orchestrate`) on a Free license raises `IrvinFeatureDisabledError`. Always check `has_feature()` before invoking gated operations in user-facing code.

## Activating a license

The activation pipeline performs four checks in order:

1. JWT signature verification against the embedded RSA public key
2. Machine fingerprint validation against the token's hardware ID
3. Expiration date check
4. Optional Gumroad API verification (when an access token is configured)

```python
async with irvin_session() as session:
    result = await session.license.activate("IRVIN-PRO-XXXX-YYYY-ZZZZ")

    if result.success:
        print(f"Tier: {result.tier}")
        print(f"Expires: {result.expires}")
        print(f"Features: {', '.join(result.features)}")
    else:
        print("Activation failed")
```

### LicenseActivationResult fields

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `success` | `bool` | Whether activation completed successfully. |
| `tier` | `str` | The tier granted by this license. |
| `expires` | `str` or `None` | Expiration date, or `None` for perpetual. |
| `fingerprint` | `str` | Machine fingerprint the license is bound to. |
| `is_valid` | `bool` | Whether the license passed verification. |
| `features` | `list[str]` | Feature flags enabled by this license. |

Empty or whitespace-only keys raise `IrvinValidationError` before reaching the Rust layer.

## Deactivating a license

Deactivation destroys the encrypted vault, reverting the SDK to free mode.

```python
async with irvin_session() as session:
    success = session.license.deactivate()
    print("Deactivated" if success else "Deactivation failed")
```

You must activate a new key to restore Pro or Enterprise features. Use deactivation when:

* Moving your workspace to a different machine
* Transferring a license to another team member
* Troubleshooting a corrupted vault

## Shortcut helpers

The API exposes two convenience methods that combine `status()` with property checks for the most common gating patterns.

```python
async with irvin_session() as session:
    # Quick Pro check without inspecting the full status object
    if session.license.is_pro():
        print("Pro features available")

    if session.license.has_feature("swarm"):
        print("Multi-agent orchestration unlocked")
```

## Common errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinLicenseError: signature verification failed` | The key is forged or tampered | Purchase a valid key from the official vendor |
| `IrvinLicenseError: hardware mismatch` | Key bound to a different machine | Deactivate on the original machine, reactivate here |
| `IrvinLicenseError: license expired` | The key's expiration date has passed | Renew your subscription or purchase a new key |
| `IrvinValidationError: license key cannot be empty` | Passed empty string to `activate()` | Provide a valid key string |
| `IrvinFeatureDisabledError` | Called a Pro API on Free tier | Check `has_feature()` before gated calls |

> 🔴 **Danger:** Do not attempt to copy `~/.irvin/license.vault` between machines. The vault is encrypted with a key derived from the source machine's fingerprint, and the embedded hardware ID will not match on the destination.

## Full reference

```python
class LicenseAPI:
    def status(self) -> LicenseStatus: ...           
    async def activate(self, key: str) -> LicenseActivationResult: ...
    def deactivate(self) -> bool: ...                
    def is_pro(self) -> bool: ...                    
    def has_feature(self, feature: str) -> bool: ... 

@dataclass
class LicenseStatus:
    tier: str                    # "free", "pro", or "enterprise"
    is_valid: bool
    fingerprint: str
    expires: str | None
    licensee: str | None
    features: list[str]
    
    @property
    def is_pro(self) -> bool: ...
    
    @property
    def is_enterprise(self) -> bool: ...
    
    @property
    def is_free(self) -> bool: ...
    
    def has_feature(self, feature: str) -> bool: ...

@dataclass
class LicenseActivationResult:
    success: bool
    tier: str
    expires: str | None
    fingerprint: str
    is_valid: bool
    features: list[str]
```

## Production checklist

Before shipping license-gated features to production, verify:

* [ ] You check `has_feature()` before invoking Pro-only APIs to avoid runtime errors.
* [ ] You handle `IrvinLicenseError` gracefully when activation fails on customer machines.
* [ ] You never hardcode license keys in source code; load them from environment variables or secure vaults.
* [ ] You instruct users to deactivate before migrating workspaces to new hardware.
* [ ] You log the machine fingerprint during support requests to diagnose hardware mismatch errors.
* [ ] You understand that the vault at `~/.irvin/license.vault` is machine-specific and cannot be shared.
* [ ] You use `session.license.status()` (synchronous) rather than awaiting it unnecessarily.

## What to read next

* [Agents](agent.md): Bind LLM providers and run autonomous workflows that consume premium requests.
* [Swarm API](swarm.md): Orchestrate multi-agent tournaments that require a Pro license.
* [Stats API](stats.md): Track premium request usage and feature consumption across sessions.
* [Exceptions](exceptions.md): Handle `IrvinLicenseError` and `IrvinFeatureDisabledError` alongside the base exception hierarchy.
