//! Secure API key management with AES-256-GCM encryption.
//!
//! The `KeyManager` is the long-term credential store for the provider
//! subsystem. It encrypts API keys with a machine-derived master key
//! (PBKDF2 over a hardware fingerprint, 100 000 iterations) and persists
//! them to `~/.irvin/keys.toml` with `0600` permissions on Unix. An
//! in-memory cache avoids repeated decryption on the hot path.
//!
//! Resolution chain
//!
//! A call to `get_key_with_env` walks a four-step chain, returning the
//! first non-empty hit:
//!
//! 1. In-memory cache (populated on previous successful reads).
//! 2. The encrypted `keys.toml` file on disk.
//! 3. An environment variable override, when the caller supplies one
//!    (typically the `env_var` field from the catalog's `AuthConfig`).
//! 4. `None`, signalling that the provider should attempt anonymous
//!    access or fail with an authentication error.
//!
//! The plain `get_key` method skips step 3 for callers that do not have
//! access to the catalog. The smart router and `GenericProvider` use
//! `get_key_with_env` so that `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and
//! similar environment variables work out of the box.

use aes_gcm::{
    aead::{Aead, KeyInit, OsRng, rand_core::RngCore},
    Aes256Gcm, Nonce,
};
use anyhow::{Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use hmac::Hmac;
use pbkdf2::pbkdf2;
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

const PBKDF2_ITERATIONS: u32 = 100_000;
const KEY_LENGTH: usize = 32;
const NONCE_LENGTH: usize = 12;
const SALT_LENGTH: usize = 16;
const SALT_FILENAME: &str = ".salt";
const SALT_BACKUP_FILENAME: &str = ".salt.backup";
const KEYS_FILENAME: &str = "keys.toml";
const KEYS_FILE_VERSION: u32 = 1;

/// Encrypted key storage structure as it appears inside `keys.toml`. The
/// salt is stored alongside the ciphertext so that re-deriving the master
/// key after a salt rotation still works for entries written before the
/// rotation.
#[derive(Serialize, Deserialize)]
struct EncryptedKey {
    ciphertext: String,
    nonce: String,
    salt: String,
    stored_at: u64,
}

/// File format for `~/.irvin/keys.toml`. The `version` field is reserved
/// for future schema migrations; today every file is written as version 1.
#[derive(Serialize, Deserialize, Default)]
struct KeysFile {
    version: u32,
    keys: HashMap<String, EncryptedKey>,
}

/// Manages encrypted API keys with an in-memory cache and optional
/// environment-variable fallback. Thread-safe: every heavy field is
/// behind an `Arc` so the struct is cheap to clone and share across
/// providers.
#[derive(Clone)]
pub struct KeyManager {
    encryption_key: Arc<[u8; KEY_LENGTH]>,
    keys_path: PathBuf,
    salt_dir: PathBuf,
    cache: Arc<RwLock<HashMap<String, String>>>,
    env_lookup: Arc<dyn Fn(&str) -> Option<String> + Send + Sync>,
}

impl std::fmt::Debug for KeyManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeyManager")
            .field("keys_path", &self.keys_path)
            .field("salt_dir", &self.salt_dir)
            .finish_non_exhaustive()
    }
}

impl KeyManager {
    /// Build a `KeyManager` that persists encrypted keys under
    /// `~/.irvin/keys.toml` and derives the master key from the host
    /// fingerprint. This is the entry point the registry uses at startup.
    pub fn new() -> Result<Self> {
        let base_dir = Self::default_base_dir()?;
        std::fs::create_dir_all(&base_dir)
            .with_context(|| format!("Failed to create {:?}", base_dir))?;
        Self::with_paths(
            base_dir.join(KEYS_FILENAME),
            base_dir,
            Arc::new(|name| std::env::var(name).ok()),
        )
    }

    /// Build a `KeyManager` with an ephemeral random master key and an
    /// in-memory cache. Nothing is persisted to disk. Used as a fallback
    /// when the on-disk keyring is unavailable (CI, containers without a
    /// writable home) and by tests that must not touch the real keyring.
    pub fn new_in_memory() -> Self {
        let mut key = [0u8; KEY_LENGTH];
        OsRng.fill_bytes(&mut key);
        Self {
            encryption_key: Arc::new(key),
            keys_path: PathBuf::from("/dev/null"),
            salt_dir: PathBuf::from("/dev/null"),
            cache: Arc::new(RwLock::new(HashMap::new())),
            env_lookup: Arc::new(|_| None),
        }
    }

    /// Build a `KeyManager` that reads and writes keys from an explicit
    /// path. The salt file is looked up next to the keys file so the two
    /// stay in sync when the manager is relocated (for example in tests).
    pub fn with_path(keys_path: PathBuf) -> Result<Self> {
        let salt_dir = keys_path
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        Self::with_paths(
            keys_path,
            salt_dir,
            Arc::new(|name| std::env::var(name).ok()),
        )
    }

    /// Build a `KeyManager` pre-seeded with explicit credentials. The
    /// keys live only in the in-memory cache and are never persisted, so
    /// this constructor is safe to call from FFI boundaries that already
    /// hold a secret in memory.
    pub fn with_credentials(credentials: HashMap<String, String>) -> Result<Self> {
        let mut cache = HashMap::with_capacity(credentials.len());
        for (provider, key) in credentials {
            cache.insert(provider.to_lowercase(), key);
        }
        debug!("KeyManager initialized with {} in-memory credentials", cache.len());
        Ok(Self {
            encryption_key: Arc::new(Self::derive_fingerprint_key()?),
            keys_path: PathBuf::from("/dev/null"),
            salt_dir: PathBuf::from("/dev/null"),
            cache: Arc::new(RwLock::new(cache)),
            env_lookup: Arc::new(|name| std::env::var(name).ok()),
        })
    }

    /// Internal constructor shared by every public entry point. Tests use
    /// it to inject a deterministic environment lookup instead of
    /// mutating `std::env`.
    fn with_paths(
        keys_path: PathBuf,
        salt_dir: PathBuf,
        env_lookup: Arc<dyn Fn(&str) -> Option<String> + Send + Sync>,
    ) -> Result<Self> {
        let encryption_key = Self::derive_fingerprint_key_with_salt_dir(&salt_dir)?;
        debug!(
            keys = %keys_path.display(),
            salt_dir = %salt_dir.display(),
            "KeyManager initialized"
        );
        Ok(Self {
            encryption_key: Arc::new(encryption_key),
            keys_path,
            salt_dir,
            cache: Arc::new(RwLock::new(HashMap::new())),
            env_lookup,
        })
    }

    fn default_base_dir() -> Result<PathBuf> {
        let home = dirs::home_dir().context("Cannot determine home directory")?;
        Ok(home.join(".irvin"))
    }

    /// Derive the master encryption key from the machine fingerprint and
    /// the salt stored next to the keys file.
    fn derive_fingerprint_key() -> Result<[u8; KEY_LENGTH]> {
        let base_dir = Self::default_base_dir()?;
        std::fs::create_dir_all(&base_dir)
            .with_context(|| format!("Failed to create {:?}", base_dir))?;
        Self::derive_fingerprint_key_with_salt_dir(&base_dir)
    }

    fn derive_fingerprint_key_with_salt_dir(salt_dir: &PathBuf) -> Result<[u8; KEY_LENGTH]> {
        let fingerprint = Self::get_machine_fingerprint();
        let salt = Self::get_or_create_salt(salt_dir)?;
        let mut key = [0u8; KEY_LENGTH];
        pbkdf2::<Hmac<Sha256>>(fingerprint.as_bytes(), &salt, PBKDF2_ITERATIONS, &mut key)
            .map_err(|e| anyhow::anyhow!("PBKDF2 key derivation failed: {}", e))?;
        debug!(
            "Derived encryption key from fingerprint ({} iterations)",
            PBKDF2_ITERATIONS
        );
        Ok(key)
    }

    /// Compute a stable identifier for the current host. The primary
    /// source is `machine-uid`; when that is unavailable we fall back to
    /// hostname plus username, which is sufficient to prevent accidental
    /// cross-machine decryption but should not be relied on for security.
    fn get_machine_fingerprint() -> String {
        #[cfg(not(target_os = "windows"))]
        if let Ok(uid) = machine_uid::get() {
            if !uid.is_empty() {
                return format!("irvin-v1:{}", hex::encode(&uid));
            }
        }

        #[cfg(target_os = "windows")]
        if let Ok(name) = std::env::var("COMPUTERNAME").or_else(|_| std::env::var("USERNAME")) {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                return format!("irvin-v1-win:{}", trimmed);
            }
        }

        let hostname = hostname::get()
            .map(|h| h.to_string_lossy().to_string())
            .unwrap_or_else(|_| "unknown-host".to_string());

        let username = whoami::username();

        format!("irvin-v1-fallback:{}:{}", hostname, username)
    }

    fn salt_path(salt_dir: &PathBuf) -> PathBuf {
        salt_dir.join(SALT_FILENAME)
    }

    fn salt_backup_path(salt_dir: &PathBuf) -> PathBuf {
        salt_dir.join(SALT_BACKUP_FILENAME)
    }

    /// Load the salt file, restoring from the backup copy when the
    /// primary has been deleted. Returns an error only when both copies
    /// are missing or corrupt; a fresh install generates a new salt.
    fn get_or_create_salt(salt_dir: &PathBuf) -> Result<Vec<u8>> {
        let salt_path = Self::salt_path(salt_dir);
        let backup_path = Self::salt_backup_path(salt_dir);

        if let Some(salt) = Self::try_read_valid_salt(&salt_path)? {
            return Ok(salt);
        }

        if let Some(salt) = Self::try_read_valid_salt(&backup_path)? {
            info!("Salt file missing or invalid, restored from backup at {:?}", backup_path);
            if let Some(parent) = salt_path.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            std::fs::write(&salt_path, &salt).context("Failed to restore salt from backup")?;
            return Ok(salt);
        }

        if salt_path.exists() {
            warn!(
                "Salt file at {:?} has unexpected length, creating forensic backup before regenerating",
                salt_path
            );
            let forensic_path = salt_dir.join(format!("{}.corrupt.{}", SALT_FILENAME, std::process::id()));
            let _ = std::fs::copy(&salt_path, &forensic_path);
        }

        if backup_path.exists() {
            return Err(anyhow::anyhow!(
                "Salt file missing and backup at {:?} is corrupt.\n\
                 Data cannot be recovered automatically.\n\
                 Restore {} from a known-good backup OR\n\
                 delete both salt files and re-enter API keys (`irvin config set ...`).",
                backup_path,
                salt_path.display()
            ));
        }

        let mut salt = vec![0u8; SALT_LENGTH];
        OsRng.fill_bytes(&mut salt);
        if let Some(parent) = salt_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(&salt_path, &salt).context("Failed to write salt file")?;
        std::fs::write(&backup_path, &salt).context("Failed to write salt backup file")?;
        debug!("Generated new salt at {:?}", salt_path);
        Ok(salt)
    }

    fn try_read_valid_salt(path: &PathBuf) -> Result<Option<Vec<u8>>> {
        if !path.exists() {
            return Ok(None);
        }
        let data = std::fs::read(path)
            .with_context(|| format!("Failed to read salt file at {:?}", path))?;
        if data.len() == SALT_LENGTH {
            Ok(Some(data))
        } else {
            Ok(None)
        }
    }

    fn encrypt(&self, plaintext: &str) -> Result<EncryptedKey> {
        let cipher = Aes256Gcm::new_from_slice(&*self.encryption_key)
            .map_err(|e| anyhow::anyhow!("Failed to create cipher: {}", e))?;
        let mut nonce_bytes = [0u8; NONCE_LENGTH];
        OsRng.fill_bytes(&mut nonce_bytes);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let ciphertext = cipher
            .encrypt(nonce, plaintext.as_bytes())
            .map_err(|e| anyhow::anyhow!("Encryption failed: {}", e))?;
        let salt = Self::get_or_create_salt(&self.salt_dir)?;
        Ok(EncryptedKey {
            ciphertext: BASE64.encode(&ciphertext),
            nonce: BASE64.encode(&nonce_bytes),
            salt: BASE64.encode(&salt),
            stored_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        })
    }

    fn decrypt(&self, encrypted: &EncryptedKey) -> Result<String> {
        let cipher = Aes256Gcm::new_from_slice(&*self.encryption_key)
            .map_err(|e| anyhow::anyhow!("Failed to create cipher: {}", e))?;
        let ciphertext = BASE64
            .decode(&encrypted.ciphertext)
            .context("Invalid ciphertext base64")?;
        let nonce_bytes = BASE64
            .decode(&encrypted.nonce)
            .context("Invalid nonce base64")?;
        if nonce_bytes.len() != NONCE_LENGTH {
            anyhow::bail!(
                "Invalid nonce length: expected {}, got {}",
                NONCE_LENGTH,
                nonce_bytes.len()
            );
        }
        let nonce = Nonce::from_slice(&nonce_bytes);
        let plaintext = cipher.decrypt(nonce, ciphertext.as_ref()).map_err(|e| {
            anyhow::anyhow!(
                "Decryption failed (key may be corrupted or from a different machine): {}",
                e
            )
        })?;
        String::from_utf8(plaintext).context("Decrypted data is not valid UTF-8")
    }

    fn load_keys_file(&self) -> Result<KeysFile> {
        if !self.keys_path.exists() {
            return Ok(KeysFile::default());
        }
        let content = std::fs::read_to_string(&self.keys_path)
            .with_context(|| format!("Failed to read keys file: {:?}", self.keys_path))?;
        let keys_file: KeysFile = toml::from_str(&content)
            .with_context(|| format!("Failed to parse keys file: {:?}", self.keys_path))?;
        Ok(keys_file)
    }

    fn save_keys_file(&self, keys_file: &KeysFile) -> Result<()> {
        let content =
            toml::to_string_pretty(keys_file).context("Failed to serialize keys file")?;
        let temp_path = self.keys_path.with_extension("toml.tmp");
        if let Some(parent) = temp_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(&temp_path, &content).context("Failed to write temp keys file")?;
        std::fs::rename(&temp_path, &self.keys_path).context("Failed to rename keys file")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o600);
            if let Err(e) = std::fs::set_permissions(&self.keys_path, perms) {
                warn!(
                    path = %self.keys_path.display(),
                    error = %e,
                    "Failed to set 0600 permissions on keys file (filesystem may not support POSIX modes)"
                );
            }
        }
        debug!("Saved keys file to {:?}", self.keys_path);
        Ok(())
    }

    /// Persist an API key for `provider`. The key is encrypted with the
    /// machine-derived master key, written to `keys.toml` atomically, and
    /// seeded into the in-memory cache so the next `get_key` call does
    /// not have to decrypt again.
    pub async fn save_key(&self, provider: &str, api_key: &str) -> Result<()> {
        let provider_lower = provider.to_lowercase();
        let encrypted = self
            .encrypt(api_key)
            .with_context(|| format!("Failed to encrypt key for provider '{}'", provider))?;
        let mut keys_file = self.load_keys_file()?;
        keys_file.version = KEYS_FILE_VERSION;
        keys_file.keys.insert(provider_lower.clone(), encrypted);
        self.save_keys_file(&keys_file)?;
        self.cache
            .write()
            .await
            .insert(provider_lower, api_key.to_string());
        info!("Saved encrypted API key for provider '{}'", provider);
        Ok(())
    }

    /// Resolve an API key for `provider` through the cache and the
    /// encrypted file only. Environment variables are not consulted; use
    /// `get_key_with_env` when the catalog supplies an `env_var` override.
    pub async fn get_key(&self, provider: &str) -> Result<Option<String>> {
        self.get_key_with_env(provider, None).await
    }

    /// Resolve an API key for `provider` walking the full chain: cache,
    /// encrypted file, then the optional environment variable. When the
    /// environment variable hits, its value is cached in memory so
    /// subsequent lookups skip the syscall.
    pub async fn get_key_with_env(
        &self,
        provider: &str,
        env_var: Option<&str>,
    ) -> Result<Option<String>> {
        let provider_lower = provider.to_lowercase();

        if let Some(cached) = self.cache.read().await.get(&provider_lower).cloned() {
            debug!("Retrieved key for '{}' from cache", provider);
            return Ok(Some(cached));
        }

        if let Some(encrypted) = self.load_keys_file()?.keys.get(&provider_lower) {
            let decrypted = self.decrypt(encrypted).with_context(|| {
                format!("Failed to decrypt key for provider '{}'", provider)
            })?;
            self.cache
                .write()
                .await
                .insert(provider_lower.clone(), decrypted.clone());
            debug!("Retrieved key for '{}' from encrypted file", provider);
            return Ok(Some(decrypted));
        }

        if let Some(var_name) = env_var {
            if let Some(value) = (self.env_lookup)(var_name) {
                let trimmed = value.trim();
                if !trimmed.is_empty() {
                    self.cache
                        .write()
                        .await
                        .insert(provider_lower, trimmed.to_string());
                    debug!(
                        "Retrieved key for '{}' from env var {}",
                        provider, var_name
                    );
                    return Ok(Some(trimmed.to_string()));
                }
            }
        }

        Ok(None)
    }

    /// Remove the key for `provider` from both disk and cache. Returns
    /// `true` when an entry was actually removed, `false` when the
    /// provider had no stored key.
    pub async fn delete_key(&self, provider: &str) -> Result<bool> {
        let provider_lower = provider.to_lowercase();
        let mut keys_file = self.load_keys_file()?;
        let removed = keys_file.keys.remove(&provider_lower).is_some();
        if removed {
            self.save_keys_file(&keys_file)?;
            self.cache.write().await.remove(&provider_lower);
            info!("Deleted API key for provider '{}'", provider);
        }
        Ok(removed)
    }

    /// Return every provider that has a stored key, sorted alphabetically
    /// so CLI listings are stable across runs.
    pub async fn list_providers(&self) -> Result<Vec<String>> {
        let keys_file = self.load_keys_file()?;
        let mut providers: Vec<String> = keys_file.keys.keys().cloned().collect();
        providers.sort();
        Ok(providers)
    }

    /// Convenience wrapper around `get_key` that returns a boolean.
    pub async fn has_key(&self, provider: &str) -> Result<bool> {
        Ok(self.get_key(provider).await?.is_some())
    }

    /// Drop every entry from the in-memory cache. The on-disk file is
    /// untouched. Useful after rotating a key externally or when the
    /// fingerprint of the host changes (for example after a VM clone).
    pub async fn clear_cache(&self) {
        self.cache.write().await.clear();
        debug!("Key cache cleared");
    }

    /// Path of the on-disk keys file. Exposed for diagnostics and for
    /// callers that need to back it up as part of a larger export.
    #[must_use]
    pub fn keys_path(&self) -> &PathBuf {
        &self.keys_path
    }

    /// Number of entries currently held in the in-memory cache. Exposed
    /// for observability dashboards and tests.
    #[must_use]
    pub async fn cache_size(&self) -> usize {
        self.cache.read().await.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::TempDir;

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    /// Build a `KeyManager` scoped to a fresh `TempDir`. Every call gets
    /// its own directory so tests can run in parallel without stepping on
    /// each other's salt or keys files.
    fn isolated_key_manager() -> (KeyManager, TempDir) {
        let temp_dir = TempDir::new().unwrap();
        let id = TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
        let keys_path = temp_dir.path().join(format!("keys_{}.toml", id));
        let salt_dir = temp_dir.path().to_path_buf();

        // Pre-seed a valid salt so derive_fingerprint_key_with_salt_dir
        // does not touch the real HOME.
        let mut salt = vec![0u8; SALT_LENGTH];
        OsRng.fill_bytes(&mut salt);
        std::fs::write(salt_dir.join(SALT_FILENAME), &salt).unwrap();

        let env_lookup: Arc<dyn Fn(&str) -> Option<String> + Send + Sync> =
            Arc::new(|_| None);

        let km = KeyManager::with_paths(keys_path, salt_dir, env_lookup).unwrap();
        (km, temp_dir)
    }

    fn isolated_key_manager_with_env(
        env: HashMap<String, String>,
    ) -> (KeyManager, TempDir) {
        let temp_dir = TempDir::new().unwrap();
        let id = TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
        let keys_path = temp_dir.path().join(format!("keys_{}.toml", id));
        let salt_dir = temp_dir.path().to_path_buf();

        let mut salt = vec![0u8; SALT_LENGTH];
        OsRng.fill_bytes(&mut salt);
        std::fs::write(salt_dir.join(SALT_FILENAME), &salt).unwrap();

        let env_lookup: Arc<dyn Fn(&str) -> Option<String> + Send + Sync> =
            Arc::new(move |name| env.get(name).cloned());

        let km = KeyManager::with_paths(keys_path, salt_dir, env_lookup).unwrap();
        (km, temp_dir)
    }

    #[test]
    fn encrypt_decrypt_roundtrip_preserves_plaintext() {
        let (km, _dir) = isolated_key_manager();
        let plaintext = "sk-test-1234567890abcdef";
        let encrypted = km.encrypt(plaintext).unwrap();
        assert!(!encrypted.ciphertext.is_empty());
        assert!(!encrypted.nonce.is_empty());
        let decrypted = km.decrypt(&encrypted).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn encrypt_decrypt_handles_empty_string() {
        let (km, _dir) = isolated_key_manager();
        let plaintext = "";
        let encrypted = km.encrypt(plaintext).unwrap();
        let decrypted = km.decrypt(&encrypted).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn encrypt_decrypt_handles_unicode_payloads() {
        let (km, _dir) = isolated_key_manager();
        let plaintext =
            "sk-test-日本語-Русский-\u{1F600}-áéíóú-Ω≈ç√∫";
        let encrypted = km.encrypt(plaintext).unwrap();
        let decrypted = km.decrypt(&encrypted).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn each_encryption_produces_unique_ciphertext() {
        let (km, _dir) = isolated_key_manager();
        let plaintext = "same-plaintext-every-time";
        let a = km.encrypt(plaintext).unwrap();
        let b = km.encrypt(plaintext).unwrap();
        assert_ne!(
            a.ciphertext, b.ciphertext,
            "AES-GCM must use a fresh random nonce per encryption"
        );
        assert_ne!(a.nonce, b.nonce);
    }

    #[test]
    fn decrypt_with_wrong_key_fails() {
        let (km1, _dir) = isolated_key_manager();
        let plaintext = "secret-key";
        let encrypted = km1.encrypt(plaintext).unwrap();

        let mut wrong_key = [0u8; KEY_LENGTH];
        OsRng.fill_bytes(&mut wrong_key);
        let km2 = KeyManager {
            encryption_key: Arc::new(wrong_key),
            keys_path: km1.keys_path.clone(),
            salt_dir: km1.salt_dir.clone(),
            cache: Arc::new(RwLock::new(HashMap::new())),
            env_lookup: Arc::new(|_| None),
        };

        let result = km2.decrypt(&encrypted);
        assert!(result.is_err(), "Decryption with wrong key must fail");
    }

    #[test]
    fn decrypt_rejects_tampered_ciphertext() {
        let (km, _dir) = isolated_key_manager();
        let mut encrypted = km.encrypt("secret").unwrap();
        let mut decoded = BASE64.decode(&encrypted.ciphertext).unwrap();
        if let Some(byte) = decoded.get_mut(0) {
            *byte ^= 0xFF;
        }
        encrypted.ciphertext = BASE64.encode(&decoded);
        assert!(km.decrypt(&encrypted).is_err());
    }

    #[test]
    fn decrypt_rejects_invalid_nonce_length() {
        let (km, _dir) = isolated_key_manager();
        let mut encrypted = km.encrypt("secret").unwrap();
        encrypted.nonce = BASE64.encode(&[0u8; 5]);
        let result = km.decrypt(&encrypted);
        assert!(result.is_err());
        assert!(
            result.unwrap_err().to_string().contains("Invalid nonce length"),
            "Error message must mention nonce length"
        );
    }

    #[tokio::test]
    async fn save_and_retrieve_key_roundtrip() {
        let (km, _dir) = isolated_key_manager();
        km.save_key("openai", "sk-test-key-123").await.unwrap();
        let retrieved = km.get_key("openai").await.unwrap();
        assert_eq!(retrieved, Some("sk-test-key-123".to_string()));
    }

    #[tokio::test]
    async fn save_multiple_providers_keeps_them_independent() {
        let (km, _dir) = isolated_key_manager();
        km.save_key("openai", "sk-openai-key").await.unwrap();
        km.save_key("anthropic", "sk-ant-key").await.unwrap();
        km.save_key("deepseek", "sk-deep-key").await.unwrap();

        assert_eq!(
            km.get_key("openai").await.unwrap(),
            Some("sk-openai-key".to_string())
        );
        assert_eq!(
            km.get_key("anthropic").await.unwrap(),
            Some("sk-ant-key".to_string())
        );
        assert_eq!(
            km.get_key("deepseek").await.unwrap(),
            Some("sk-deep-key".to_string())
        );
    }

    #[tokio::test]
    async fn save_overwrites_existing_entry_for_same_provider() {
        let (km, _dir) = isolated_key_manager();
        km.save_key("openai", "first-key").await.unwrap();
        km.save_key("openai", "rotated-key").await.unwrap();
        assert_eq!(
            km.get_key("openai").await.unwrap(),
            Some("rotated-key".to_string())
        );
        assert_eq!(km.list_providers().await.unwrap(), vec!["openai".to_string()]);
    }

    #[tokio::test]
    async fn delete_key_removes_from_disk_and_cache() {
        let (km, _dir) = isolated_key_manager();
        km.save_key("openai", "sk-test-key").await.unwrap();
        assert!(km.has_key("openai").await.unwrap());

        let deleted = km.delete_key("openai").await.unwrap();
        assert!(deleted);
        assert!(!km.has_key("openai").await.unwrap());
        assert_eq!(km.cache_size().await, 0);

        let deleted_again = km.delete_key("openai").await.unwrap();
        assert!(!deleted_again, "Second delete must report no-op");
    }

    #[tokio::test]
    async fn list_providers_returns_sorted_names() {
        let (km, _dir) = isolated_key_manager();
        km.save_key("openai", "k1").await.unwrap();
        km.save_key("anthropic", "k2").await.unwrap();
        km.save_key("deepseek", "k3").await.unwrap();

        let providers = km.list_providers().await.unwrap();
        assert_eq!(
            providers,
            vec![
                "anthropic".to_string(),
                "deepseek".to_string(),
                "openai".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn get_nonexistent_key_returns_none() {
        let (km, _dir) = isolated_key_manager();
        assert!(km.get_key("nonexistent").await.unwrap().is_none());
        assert!(!km.has_key("nonexistent").await.unwrap());
    }

    #[tokio::test]
    async fn provider_names_are_case_insensitive() {
        let (km, _dir) = isolated_key_manager();
        km.save_key("OpenAI", "sk-test").await.unwrap();
        assert_eq!(
            km.get_key("openai").await.unwrap(),
            Some("sk-test".to_string())
        );
        assert_eq!(
            km.get_key("OPENAI").await.unwrap(),
            Some("sk-test".to_string())
        );
        assert_eq!(
            km.get_key("OpenAi").await.unwrap(),
            Some("sk-test".to_string())
        );
    }

    #[tokio::test]
    async fn clear_cache_drops_in_memory_entries_but_preserves_disk() {
        let (km, _dir) = isolated_key_manager();
        km.save_key("openai", "sk-test").await.unwrap();
        assert_eq!(km.cache_size().await, 1);

        km.clear_cache().await;
        assert_eq!(km.cache_size().await, 0);

        // Re-reading from disk must still succeed.
        assert_eq!(
            km.get_key("openai").await.unwrap(),
            Some("sk-test".to_string())
        );
    }

    #[tokio::test]
    async fn get_key_with_env_falls_back_to_environment_variable() {
        let mut env = HashMap::new();
        env.insert("OPENAI_API_KEY".to_string(), "sk-from-env".to_string());
        let (km, _dir) = isolated_key_manager_with_env(env);

        let result = km
            .get_key_with_env("openai", Some("OPENAI_API_KEY"))
            .await
            .unwrap();
        assert_eq!(result, Some("sk-from-env".to_string()));

        // Subsequent call should hit the cache, not the env lookup.
        assert_eq!(km.cache_size().await, 1);
    }

    #[tokio::test]
    async fn get_key_prefers_disk_over_env_var() {
        let mut env = HashMap::new();
        env.insert("OPENAI_API_KEY".to_string(), "sk-from-env".to_string());
        let (km, _dir) = isolated_key_manager_with_env(env);

        km.save_key("openai", "sk-from-disk").await.unwrap();
        km.clear_cache().await;

        let result = km
            .get_key_with_env("openai", Some("OPENAI_API_KEY"))
            .await
            .unwrap();
        assert_eq!(
            result,
            Some("sk-from-disk".to_string()),
            "Disk entry must win over env var"
        );
    }

    #[tokio::test]
    async fn get_key_ignores_empty_env_var() {
        let mut env = HashMap::new();
        env.insert("OPENAI_API_KEY".to_string(), "   ".to_string());
        let (km, _dir) = isolated_key_manager_with_env(env);

        let result = km
            .get_key_with_env("openai", Some("OPENAI_API_KEY"))
            .await
            .unwrap();
        assert!(result.is_none(), "Whitespace-only env var must be ignored");
    }

    #[tokio::test]
    async fn get_key_with_no_env_var_returns_none_when_nothing_stored() {
        let (km, _dir) = isolated_key_manager();
        let result = km
            .get_key_with_env("openai", Some("OPENAI_API_KEY"))
            .await
            .unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn persisted_keys_file_has_version_one() {
        let (km, _dir) = isolated_key_manager();
        km.save_key("openai", "sk-test").await.unwrap();

        let content = std::fs::read_to_string(&km.keys_path).unwrap();
        let parsed: KeysFile = toml::from_str(&content).unwrap();
        assert_eq!(parsed.version, KEYS_FILE_VERSION);
        assert_eq!(parsed.keys.len(), 1);
    }

    #[test]
    fn new_in_memory_does_not_touch_disk() {
        let km = KeyManager::new_in_memory();
        assert_eq!(km.keys_path, PathBuf::from("/dev/null"));
        assert_eq!(km.salt_dir, PathBuf::from("/dev/null"));
    }

    #[test]
    fn with_credentials_seeds_cache_without_disk() {
        let mut creds = HashMap::new();
        creds.insert("OPENAI".to_string(), "sk-openai".to_string());
        creds.insert("anthropic".to_string(), "sk-ant".to_string());

        let km = KeyManager::with_credentials(creds).unwrap();
        assert_eq!(km.keys_path, PathBuf::from("/dev/null"));

        // The cache is synchronous on construction but exposed as async.
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            assert_eq!(
                km.get_key("openai").await.unwrap(),
                Some("sk-openai".to_string())
            );
            assert_eq!(
                km.get_key("ANTHROPIC").await.unwrap(),
                Some("sk-ant".to_string())
            );
        });
    }

    #[test]
    fn salt_is_created_when_missing_and_restored_from_backup() {
        let temp_dir = TempDir::new().unwrap();
        let salt_dir = temp_dir.path().to_path_buf();

        // First call: no salt exists → one is generated.
        let salt_a = KeyManager::get_or_create_salt(&salt_dir).unwrap();
        assert_eq!(salt_a.len(), SALT_LENGTH);
        assert!(salt_dir.join(SALT_FILENAME).exists());

        // Delete the primary, keep the backup: must restore.
        std::fs::remove_file(salt_dir.join(SALT_FILENAME)).unwrap();
        let salt_b = KeyManager::get_or_create_salt(&salt_dir).unwrap();
        assert_eq!(salt_a, salt_b, "Restored salt must match the original");
        assert!(salt_dir.join(SALT_FILENAME).exists());
    }

    #[test]
    fn salt_generation_is_fresh_when_neither_file_exists() {
        let temp_dir = TempDir::new().unwrap();
        let salt_dir = temp_dir.path().to_path_buf();

        let salt = KeyManager::get_or_create_salt(&salt_dir).unwrap();
        assert_eq!(salt.len(), SALT_LENGTH);
        assert!(
            salt.iter().any(|&b| b != 0),
            "Freshly generated salt must not be all zeros"
        );
    }

    #[test]
    fn corrupt_salt_and_backup_returns_explicit_error() {
        let temp_dir = TempDir::new().unwrap();
        let salt_dir = temp_dir.path().to_path_buf();
        std::fs::write(salt_dir.join(SALT_FILENAME), b"short").unwrap();
        std::fs::write(salt_dir.join(SALT_BACKUP_FILENAME), b"also-short").unwrap();

        let result = KeyManager::get_or_create_salt(&salt_dir);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("corrupt") || err.contains("Restore"),
            "Error must mention corruption and recovery steps, got: {}",
            err
        );
    }

    #[test]
    fn machine_fingerprint_is_deterministic() {
        let a = KeyManager::get_machine_fingerprint();
        let b = KeyManager::get_machine_fingerprint();
        assert_eq!(a, b);
        assert!(a.starts_with("irvin-v1"));
    }

    #[test]
    fn corrupt_salt_creates_forensic_backup_and_regenerates() {
        let temp_dir = TempDir::new().unwrap();
        let salt_dir = temp_dir.path().to_path_buf();

        let original_salt = KeyManager::get_or_create_salt(&salt_dir).unwrap();
        assert_eq!(original_salt.len(), SALT_LENGTH);

        let salt_path = salt_dir.join(SALT_FILENAME);
        let backup_path = salt_dir.join(SALT_BACKUP_FILENAME);
        std::fs::write(&salt_path, b"corrupted-short").unwrap();
        std::fs::remove_file(&backup_path).unwrap();

        let new_salt = KeyManager::get_or_create_salt(&salt_dir).unwrap();
        assert_eq!(new_salt.len(), SALT_LENGTH);
        assert_ne!(new_salt, original_salt, "New salt must be different");

        let forensic_files: Vec<_> = std::fs::read_dir(&salt_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                let name = e.file_name();
                let name_str = name.to_string_lossy();
                name_str.contains(".corrupt.")
            })
            .collect();
        assert_eq!(
            forensic_files.len(),
            1,
            "Expected exactly one forensic backup file"
        );

        let forensic_path = forensic_files[0].path();
        let forensic_content = std::fs::read(&forensic_path).unwrap();
        assert_eq!(forensic_content, b"corrupted-short");
    }

    #[test]
    fn missing_primary_salt_is_restored_from_backup() {
        let temp_dir = TempDir::new().unwrap();
        let salt_dir = temp_dir.path().to_path_buf();

        let original_salt = KeyManager::get_or_create_salt(&salt_dir).unwrap();

        let salt_path = salt_dir.join(SALT_FILENAME);
        std::fs::remove_file(&salt_path).unwrap();
        assert!(!salt_path.exists());

        let restored_salt = KeyManager::get_or_create_salt(&salt_dir).unwrap();
        assert_eq!(restored_salt, original_salt);
        assert!(salt_path.exists(), "Primary salt must be restored");

        let restored_content = std::fs::read(&salt_path).unwrap();
        assert_eq!(restored_content, original_salt);
    }

    #[test]
    fn both_salt_files_missing_generates_fresh_salt() {
        let temp_dir = TempDir::new().unwrap();
        let salt_dir = temp_dir.path().to_path_buf();

        assert!(!salt_dir.join(SALT_FILENAME).exists());
        assert!(!salt_dir.join(SALT_BACKUP_FILENAME).exists());

        let salt = KeyManager::get_or_create_salt(&salt_dir).unwrap();
        assert_eq!(salt.len(), SALT_LENGTH);
        assert!(salt_dir.join(SALT_FILENAME).exists());
        assert!(salt_dir.join(SALT_BACKUP_FILENAME).exists());

        let primary = std::fs::read(salt_dir.join(SALT_FILENAME)).unwrap();
        let backup = std::fs::read(salt_dir.join(SALT_BACKUP_FILENAME)).unwrap();
        assert_eq!(primary, backup);
        assert_eq!(primary, salt);
    }

    #[test]
    fn try_read_valid_salt_returns_none_for_wrong_length() {
        let temp_dir = TempDir::new().unwrap();
        let salt_path = temp_dir.path().join(SALT_FILENAME);

        std::fs::write(&salt_path, b"too-short").unwrap();

        let result = KeyManager::try_read_valid_salt(&salt_path).unwrap();
        assert!(result.is_none(), "Wrong-length salt must return None");
    }

    #[test]
    fn try_read_valid_salt_returns_none_for_missing_file() {
        let temp_dir = TempDir::new().unwrap();
        let salt_path = temp_dir.path().join("nonexistent.salt");

        let result = KeyManager::try_read_valid_salt(&salt_path).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn try_read_valid_salt_returns_some_for_correct_length() {
        let temp_dir = TempDir::new().unwrap();
        let salt_path = temp_dir.path().join(SALT_FILENAME);

        let mut valid_salt = vec![0u8; SALT_LENGTH];
        OsRng.fill_bytes(&mut valid_salt);
        std::fs::write(&salt_path, &valid_salt).unwrap();

        let result = KeyManager::try_read_valid_salt(&salt_path).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap(), valid_salt);
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn save_keys_file_sets_0600_permissions_on_unix() {
        use std::os::unix::fs::PermissionsExt;

        let (km, _dir) = isolated_key_manager();
        km.save_key("openai", "sk-test").await.unwrap();

        let metadata = std::fs::metadata(&km.keys_path).unwrap();
        let permissions = metadata.permissions();
        let mode = permissions.mode() & 0o777;

        assert_eq!(
            mode, 0o600,
            "Keys file must have 0600 permissions on Unix, got {:o}",
            mode
        );
    }

    #[tokio::test]
    async fn save_keys_file_creates_parent_directories() {
        let temp_dir = TempDir::new().unwrap();
        let nested_path = temp_dir.path().join("deeply").join("nested").join("keys.toml");
        let salt_dir = temp_dir.path().to_path_buf();

        let mut salt = vec![0u8; SALT_LENGTH];
        OsRng.fill_bytes(&mut salt);
        std::fs::write(salt_dir.join(SALT_FILENAME), &salt).unwrap();

        let env_lookup: Arc<dyn Fn(&str) -> Option<String> + Send + Sync> =
            Arc::new(|_| None);

        let km = KeyManager::with_paths(nested_path.clone(), salt_dir, env_lookup).unwrap();
        km.save_key("openai", "sk-test").await.unwrap();

        assert!(nested_path.exists(), "Parent directories must be created");
    }

    #[tokio::test]
    async fn load_keys_file_returns_empty_when_file_missing() {
        let (km, _dir) = isolated_key_manager();

        let keys_file = km.load_keys_file().unwrap();
        assert_eq!(keys_file.version, 0);
        assert!(keys_file.keys.is_empty());
    }

    #[tokio::test]
    async fn load_keys_file_parses_valid_toml() {
        let (km, _dir) = isolated_key_manager();
        km.save_key("openai", "sk-test").await.unwrap();
        km.save_key("anthropic", "sk-ant").await.unwrap();

        let keys_file = km.load_keys_file().unwrap();
        assert_eq!(keys_file.version, KEYS_FILE_VERSION);
        assert_eq!(keys_file.keys.len(), 2);
        assert!(keys_file.keys.contains_key("openai"));
        assert!(keys_file.keys.contains_key("anthropic"));
    }

    #[tokio::test]
    async fn get_key_with_env_chain_cache_wins_over_everything() {
        let mut env = HashMap::new();
        env.insert("OPENAI_API_KEY".to_string(), "sk-from-env".to_string());
        let (km, _dir) = isolated_key_manager_with_env(env);

        km.save_key("openai", "sk-from-disk").await.unwrap();

        km.cache.write().await.insert("openai".to_string(), "sk-from-cache".to_string());

        let result = km
            .get_key_with_env("openai", Some("OPENAI_API_KEY"))
            .await
            .unwrap();
        assert_eq!(result, Some("sk-from-cache".to_string()));
    }

    #[tokio::test]
    async fn get_key_with_env_chain_disk_wins_over_env() {
        let mut env = HashMap::new();
        env.insert("OPENAI_API_KEY".to_string(), "sk-from-env".to_string());
        let (km, _dir) = isolated_key_manager_with_env(env);

        km.save_key("openai", "sk-from-disk").await.unwrap();
        km.clear_cache().await;

        let result = km
            .get_key_with_env("openai", Some("OPENAI_API_KEY"))
            .await
            .unwrap();
        assert_eq!(result, Some("sk-from-disk".to_string()));
    }

    #[tokio::test]
    async fn get_key_with_env_chain_env_is_last_resort() {
        let mut env = HashMap::new();
        env.insert("OPENAI_API_KEY".to_string(), "sk-from-env".to_string());
        let (km, _dir) = isolated_key_manager_with_env(env);

        let result = km
            .get_key_with_env("openai", Some("OPENAI_API_KEY"))
            .await
            .unwrap();
        assert_eq!(result, Some("sk-from-env".to_string()));
        assert_eq!(km.cache_size().await, 1);
    }

    #[tokio::test]
    async fn get_key_with_env_returns_none_when_all_sources_empty() {
        let (km, _dir) = isolated_key_manager();

        let result = km
            .get_key_with_env("openai", Some("OPENAI_API_KEY"))
            .await
            .unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn derive_fingerprint_key_with_salt_dir_is_deterministic() {
        let temp_dir = TempDir::new().unwrap();
        let salt_dir = temp_dir.path().to_path_buf();

        let mut salt = vec![0u8; SALT_LENGTH];
        OsRng.fill_bytes(&mut salt);
        std::fs::write(salt_dir.join(SALT_FILENAME), &salt).unwrap();

        let key1 = KeyManager::derive_fingerprint_key_with_salt_dir(&salt_dir).unwrap();
        let key2 = KeyManager::derive_fingerprint_key_with_salt_dir(&salt_dir).unwrap();

        assert_eq!(key1, key2, "Same salt + fingerprint must produce same key");
    }

    #[test]
    fn different_salts_produce_different_keys() {
        let temp_dir1 = TempDir::new().unwrap();
        let temp_dir2 = TempDir::new().unwrap();
        let salt_dir1 = temp_dir1.path().to_path_buf();
        let salt_dir2 = temp_dir2.path().to_path_buf();

        let mut salt1 = vec![0u8; SALT_LENGTH];
        let mut salt2 = vec![0u8; SALT_LENGTH];
        OsRng.fill_bytes(&mut salt1);
        OsRng.fill_bytes(&mut salt2);

        std::fs::write(salt_dir1.join(SALT_FILENAME), &salt1).unwrap();
        std::fs::write(salt_dir2.join(SALT_FILENAME), &salt2).unwrap();

        let key1 = KeyManager::derive_fingerprint_key_with_salt_dir(&salt_dir1).unwrap();
        let key2 = KeyManager::derive_fingerprint_key_with_salt_dir(&salt_dir2).unwrap();

        assert_ne!(key1, key2, "Different salts must produce different keys");
    }

    #[test]
    fn encrypt_stores_timestamp() {
        let (km, _dir) = isolated_key_manager();
        let encrypted = km.encrypt("test").unwrap();

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();

        assert!(
            encrypted.stored_at <= now && encrypted.stored_at >= now - 10,
            "Timestamp {} must be recent (now: {})",
            encrypted.stored_at,
            now
        );
    }

    #[test]
    fn encrypt_stores_salt_alongside_ciphertext() {
        let (km, _dir) = isolated_key_manager();
        let encrypted = km.encrypt("test").unwrap();

        // El salt almacenado debe coincidir con el del directorio
        let salt_path = km.salt_dir.join(SALT_FILENAME);
        let disk_salt = std::fs::read(&salt_path).unwrap();
        let stored_salt = BASE64.decode(&encrypted.salt).unwrap();

        assert_eq!(stored_salt, disk_salt);
    }

    #[test]
    fn decrypt_validates_nonce_length_before_attempting_decryption() {
        let (km, _dir) = isolated_key_manager();
        let mut encrypted = km.encrypt("test").unwrap();

        encrypted.nonce = BASE64.encode(&[0u8; 5]);
        let result = km.decrypt(&encrypted);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("nonce"));

        encrypted.nonce = BASE64.encode(&[0u8; 20]);
        let result = km.decrypt(&encrypted);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("nonce"));
    }

    #[test]
    fn decrypt_rejects_invalid_base64_in_ciphertext() {
        let (km, _dir) = isolated_key_manager();
        let mut encrypted = km.encrypt("test").unwrap();
        encrypted.ciphertext = "not-valid-base64!!!".to_string();

        let result = km.decrypt(&encrypted);
        assert!(result.is_err());
    }

    #[test]
    fn decrypt_rejects_invalid_base64_in_nonce() {
        let (km, _dir) = isolated_key_manager();
        let mut encrypted = km.encrypt("test").unwrap();
        encrypted.nonce = "invalid-base64!!!".to_string();

        let result = km.decrypt(&encrypted);
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn save_keys_file_uses_atomic_rename() {
        let (km, _dir) = isolated_key_manager();

        for i in 0..10 {
            km.save_key(&format!("provider_{}", i), &format!("key_{}", i))
                .await
                .unwrap();
        }

        let keys_file = km.load_keys_file().unwrap();
        assert_eq!(keys_file.keys.len(), 10);

        let temp_files: Vec<_> = std::fs::read_dir(km.keys_path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .ends_with(".toml.tmp")
            })
            .collect();
        assert_eq!(temp_files.len(), 0, "No temp files should remain");
    }

    #[test]
    fn salt_path_joins_correctly() {
        let base = PathBuf::from("/some/dir");
        let salt_path = KeyManager::salt_path(&base);
        assert_eq!(salt_path, PathBuf::from("/some/dir/.salt"));
    }

    #[test]
    fn salt_backup_path_joins_correctly() {
        let base = PathBuf::from("/some/dir");
        let backup_path = KeyManager::salt_backup_path(&base);
        assert_eq!(backup_path, PathBuf::from("/some/dir/.salt.backup"));
    }

    #[test]
    fn keys_path_accessor_returns_correct_path() {
        let (km, _dir) = isolated_key_manager();
        assert_eq!(km.keys_path(), &km.keys_path);
    }

    #[tokio::test]
    async fn concurrent_saves_do_not_corrupt_file() {
        let (km, _dir) = isolated_key_manager();
        let km = Arc::new(km);

        let mut handles = vec![];
        for i in 0..20 {
            let km_clone = Arc::clone(&km);
            handles.push(tokio::spawn(async move {
                km_clone
                    .save_key(&format!("provider_{}", i), &format!("key_{}", i))
                    .await
                    .unwrap();
            }));
        }

        for handle in handles {
            handle.await.unwrap();
        }
        let keys_file = km.load_keys_file().unwrap();
        assert_eq!(keys_file.keys.len(), 20);
    }
}
