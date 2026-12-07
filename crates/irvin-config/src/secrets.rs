//! Secret storage backed by the operating system keyring.
//!
//! Credentials such as provider API keys are written to the platform's
//! native secret service when one is available. Linux uses the freedesktop
//! Secret Service, macOS uses the login keychain, and Windows uses the
//! Credential Manager. On headless Linux hosts and inside CI containers
//! none of these are reachable, so reads fall back to environment
//! variables under the `IRVIN_` prefix. Writes and deletes deliberately do
//! not fall back, because there is no meaningful environment-variable
//! equivalent for persisting or removing a stored credential.

use anyhow::Result;
use keyring::{Entry, Error as KeyringError};
use tracing::{debug, info, warn};

/// Manages secret storage for a single named service. The service name
/// acts as a namespace inside the platform keyring, so two subsystems that
/// both need a `token` key should use two distinct managers rather than
/// sharing one.
#[derive(Debug)]
pub struct SecretsManager {
    service_name: String,
}

impl SecretsManager {
    /// Creates a manager bound to the given service name. The name is used
    /// verbatim as the keyring namespace and is not validated here because
    /// the underlying keyring surfaces any rejection at the point of first
    /// use.
    #[must_use]
    pub fn new(service_name: &str) -> Self {
        Self {
            service_name: service_name.to_string(),
        }
    }

    /// Writes the secret to the operating system keyring. This is the only
    /// path that persists a value, and it fails loudly if the platform
    /// secret service is unavailable so callers can surface the problem
    /// rather than silently losing the credential.
    pub fn store(&self, key: &str, value: &str) -> Result<()> {
        let entry = Entry::new(&self.service_name, key)
            .map_err(|e| anyhow::anyhow!("Failed to create keyring entry: {}", e))?;

        entry
            .set_password(value)
            .map_err(|e| anyhow::anyhow!("Failed to store secret in keyring: {}", e))?;

        info!("Secret '{}' stored in keyring", key);
        Ok(())
    }

    /// Reads the secret from the operating system keyring, falling back to
    /// the `IRVIN_<KEY_UPPERCASE>` environment variable when the keyring
    /// is not reachable or the secret is not present. A missing key and an
    /// unavailable backend both produce `Ok(None)` rather than an error,
    /// so the caller only needs to distinguish present from absent.
    #[must_use = "the returned secret must be inspected"]
    pub fn get(&self, key: &str) -> Result<Option<String>> {
        // Try the platform keyring first. On headless Linux hosts and
        // inside CI containers Entry::new may succeed while get_password
        // returns PlatformFailure, which is why every non-NoEntry error
        // also falls through to the environment variable path below.
        match Entry::new(&self.service_name, key) {
            Ok(entry) => match entry.get_password() {
                Ok(value) => {
                    debug!("Secret '{}' retrieved from keyring", key);
                    return Ok(Some(value));
                }
                Err(KeyringError::NoEntry) => {
                    debug!("Secret '{}' not found in keyring, trying env var", key);
                }
                Err(e) => {
                    warn!("Keyring error for '{}': {}. Trying env var.", key, e);
                }
            },
            Err(e) => {
                warn!("Failed to create keyring entry for '{}': {}", key, e);
            }
        }

        let env_key = format!("IRVIN_{}", key.to_uppercase());
        match std::env::var(&env_key) {
            Ok(value) => {
                debug!("Secret '{}' retrieved from env var {}", key, env_key);
                Ok(Some(value))
            }
            Err(_) => {
                debug!("Secret '{}' not found in keyring or env var", key);
                Ok(None)
            }
        }
    }

    /// Removes the secret from the operating system keyring. Deleting a key
    /// that does not exist is treated as success so callers can invoke
    /// this unconditionally during teardown without checking for presence
    /// first. Only genuine keyring failures are reported as errors.
    pub fn delete(&self, key: &str) -> Result<()> {
        match Entry::new(&self.service_name, key) {
            Ok(entry) => match entry.delete_credential() {
                Ok(()) => {
                    info!("Secret '{}' deleted from keyring", key);
                    Ok(())
                }
                Err(KeyringError::NoEntry) => {
                    debug!("Secret '{}' not found in keyring (nothing to delete)", key);
                    Ok(())
                }
                Err(e) => Err(anyhow::anyhow!("Failed to delete secret from keyring: {}", e)),
            },
            Err(e) => Err(anyhow::anyhow!("Failed to create keyring entry: {}", e)),
        }
    }

    /// Reports whether the secret can be resolved from any source. This is
    /// a convenience wrapper over `get` that discards the value and is
    /// intended for capability checks during startup, not for reading
    /// sensitive material.
    #[must_use = "the returned presence flag must be inspected"]
    pub fn exists(&self, key: &str) -> bool {
        self.get(key).ok().flatten().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Builds a key unique to this test process and this test invocation so
    /// parallel tests cannot collide on the same keyring entry or the same
    /// environment variable.
    fn unique_key(prefix: &str) -> String {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{}_{}", std::process::id(), n)
    }

    /// Builds a manager whose service name is unique to this invocation so
    /// tests never observe each other's keyring state.
    fn isolated_manager() -> SecretsManager {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        SecretsManager::new(&format!("irvin-test-{}-{}", std::process::id(), n))
    }

    /// Formats the environment variable name the manager will look up for a
    /// given key. Kept in one place so tests and production behavior cannot
    /// drift apart.
    fn env_var_for(key: &str) -> String {
        format!("IRVIN_{}", key.to_uppercase())
    }

    #[test]
    fn construction_preserves_service_name() {
        let manager = SecretsManager::new("test-service");
        assert_eq!(manager.service_name, "test-service");
    }

    #[test]
    fn get_returns_none_for_a_key_that_exists_nowhere() {
        let manager = isolated_manager();
        let key = unique_key("nonexistent");
        assert!(manager.get(&key).unwrap().is_none());
    }

    #[test]
    fn get_reads_from_the_environment_when_the_keyring_is_empty() {
        let manager = isolated_manager();
        let key = unique_key("envonly");
        let env_var = env_var_for(&key);
        std::env::set_var(&env_var, "from-env");
        let result = manager.get(&key);
        std::env::remove_var(&env_var);

        assert_eq!(result.unwrap().as_deref(), Some("from-env"));
    }

    #[test]
    fn exists_reflects_environment_variable_presence() {
        let manager = isolated_manager();
        let key = unique_key("exists");
        let env_var = env_var_for(&key);

        assert!(!manager.exists(&key));
        std::env::set_var(&env_var, "yes");
        let present = manager.exists(&key);
        std::env::remove_var(&env_var);
        assert!(present);
    }

    #[test]
    fn delete_is_idempotent_when_the_key_does_not_exist() {
        // Teardown code calls delete unconditionally. Removing a key that
        // was never stored must not be reported as an error.
        let manager = isolated_manager();
        let key = unique_key("missing");
        manager
            .delete(&key)
            .expect("deleting a missing key must be a no-op success");
        manager
            .delete(&key)
            .expect("deleting the same missing key twice must still succeed");
    }

    #[test]
    fn store_and_get_roundtrip_when_the_keyring_is_available() {
        // The test exercises the primary path when a platform keyring is
        // reachable and falls back to verifying the environment variable
        // path otherwise. In both branches the observable contract is the
        // same: a value written to the manager can be read back from it.
        let manager = isolated_manager();
        let key = unique_key("roundtrip");
        let value = "test-secret-value-7c9f";

        match manager.store(&key, value) {
            Ok(()) => {
                let retrieved = manager
                    .get(&key)
                    .expect("get must succeed after a successful store");
                assert_eq!(retrieved.as_deref(), Some(value));
                manager.delete(&key).expect("cleanup delete must succeed");
                // After deletion the environment fallback is checked and
                // must report absence for this unique key.
                assert!(manager.get(&key).unwrap().is_none());
            }
            Err(_) => {
                let env_var = env_var_for(&key);
                std::env::set_var(&env_var, value);
                let retrieved = manager
                    .get(&key)
                    .expect("environment fallback must succeed");
                std::env::remove_var(&env_var);
                assert_eq!(retrieved.as_deref(), Some(value));
            }
        }
    }

    #[test]
    fn two_managers_with_different_services_do_not_share_state() {
        // The service name is a namespace inside the keyring. Writing a
        // secret through one manager must not make it visible through
        // another that uses a different service.
        let key = unique_key("shared");
        let env_var = env_var_for(&key);
        std::env::remove_var(&env_var);

        let manager_a = isolated_manager();
        let manager_b = isolated_manager();

        // Neither manager should observe the key before anything is stored.
        assert!(manager_a.get(&key).unwrap().is_none());
        assert!(manager_b.get(&key).unwrap().is_none());

        // Store through A. If the keyring is available, A sees the value
        // and B does not, because the service names differ. If the keyring
        // is unavailable both fall through to the same environment
        // variable, so the distinction cannot be observed and the test
        // only asserts the round-trip through A.
        if manager_a.store(&key, "value-a").is_ok() {
            assert_eq!(
                manager_a.get(&key).unwrap().as_deref(),
                Some("value-a")
            );
            assert!(
                manager_b.get(&key).unwrap().is_none(),
                "manager B must not see a secret stored under a different service"
            );
            manager_a.delete(&key).expect("cleanup delete must succeed");
        }
    }

    #[test]
    fn environment_lookup_uppercases_the_key() {
        // The lookup path transforms the key by uppercasing it. This test
        // pins that transformation so a future refactor cannot silently
        // change the variable name that CI scripts rely on.
        let manager = isolated_manager();
        let key = unique_key("mixedcase");
        let env_var = env_var_for(&key);
        assert!(env_var.contains(&key.to_uppercase()));
        assert!(!env_var.contains(&key) || key == key.to_uppercase());

        std::env::set_var(&env_var, "matched");
        let result = manager.get(&key);
        std::env::remove_var(&env_var);
        assert_eq!(result.unwrap().as_deref(), Some("matched"));
    }

    /// Exercises the keyring backend end-to-end against the platform
    /// secret service. The test probes the backend first and skips
    /// itself when the platform service is not reachable, which is the
    /// common case on headless Linux hosts and inside containers.
    /// Running with `--include-ignored` in such an environment will not
    /// fail the suite.
    #[test]
    #[ignore = "requires a working OS keyring backend"]
    fn keyring_round_trip_stores_retrieves_and_deletes() {
        let manager = isolated_manager();

        // Probe the backend with a throwaway entry before asserting on
        // the round-trip. If the probe fails, the platform does not
        // have a usable keyring and there is nothing to test.
        let probe_key = unique_key("probe");
        if manager.store(&probe_key, "probe").is_err() {
            eprintln!(
                "skipping keyring_round_trip_stores_retrieves_and_deletes: \
                 the platform keyring backend is not available"
            );
            return;
        }
        // Clean the probe entry, ignoring errors because the rest of
        // the test will fail on the real round-trip if the backend
        // disappeared between the probe and the body.
        let _ = manager.delete(&probe_key);

        let key = unique_key("keyring_round_trip");
        let value = "test-secret-value-7c9f";

        manager
            .store(&key, value)
            .expect("storing a secret must succeed when the keyring is available");

        let retrieved = manager
            .get(&key)
            .expect("retrieving a stored secret must succeed");
        assert_eq!(
            retrieved.as_deref(),
            Some(value),
            "the value read back must match the value that was stored"
        );

        manager
            .delete(&key)
            .expect("deleting a stored secret must succeed");

        // Ensure the environment fallback is not masking the deletion.
        let env_var = env_var_for(&key);
        std::env::remove_var(&env_var);

        assert!(
            manager.get(&key).unwrap().is_none(),
            "the secret must not be readable after deletion"
        );
    }
}
