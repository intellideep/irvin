//! Provider catalog module for dynamic provider configuration.
//!
//! This module orchestrates the lifecycle of the provider catalog: loading
//! definitions from an embedded JSON payload, caching them locally for
//! offline operation, and optionally refreshing from a remote URL configured
//! via `IRVIN_PROVIDER_CATALOG_URL`. Every loaded catalog is validated
//! through the `loader` module before being accepted, so a malformed or
//! schema-incompatible payload never reaches the registry.
//!
//! The catalog is intentionally conservative about refreshes: remote fetches
//! use `If-None-Match` with the last known ETag, so a 304 response short-
//! circuits the entire merge pipeline and avoids rewriting the local cache
//! when nothing has changed. When no remote URL is configured the catalog
//! becomes a static view over the embedded defaults.

pub mod definition;
pub mod loader;

pub use definition::*;
pub use loader::*;

use anyhow::{Context, Result};
use parking_lot::RwLock;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

/// Default path for the local catalog cache, relative to the user's home
/// directory. The cache survives restarts so the engine can boot without
/// network access on subsequent runs.
const LOCAL_CACHE_FILENAME: &str = "providers.cache.json";

/// Absolute upper bound applied to the HTTP client timeout regardless of
/// what the catalog declares. Prevents a misconfigured `request_timeout_secs`
/// from hanging bootstrap indefinitely.
const MAX_HTTP_TIMEOUT_SECS: u64 = 30;

/// Per-request timeout applied specifically to remote refresh operations.
/// Kept lower than `MAX_HTTP_TIMEOUT_SECS` so a flaky CDN does not block
/// the engine's startup path.
const REMOTE_FETCH_TIMEOUT_SECS: u64 = 10;

/// Provider catalog that manages provider definitions dynamically. The
/// struct holds the active provider map behind a `RwLock` so readers
/// (the registry, the smart router) never block each other, and a
/// `reqwest::Client` pre-configured with the catalog-declared timeout.
#[derive(Debug)]
pub struct ProviderCatalog {
    providers: RwLock<HashMap<String, Arc<ProviderDefinition>>>,
    source_url: Option<String>,
    local_cache: PathBuf,
    etag: RwLock<Option<String>>,
    refresh_interval: Duration,
    client: reqwest::Client,
}

impl ProviderCatalog {
    /// Bootstrap the catalog following a three-step precedence chain:
    ///
    /// 1. Load the embedded `default.json` as the guaranteed baseline.
    /// 2. Attempt to overlay a local cache file so the engine can run
    ///    with a previously-fetched catalog when offline.
    /// 3. If `IRVIN_PROVIDER_CATALOG_URL` is set, try a remote refresh
    ///    and persist the result to the cache for the next run.
    ///
    /// Failures at steps 2 and 3 are logged but never fatal: the engine
    /// always ends up with at least the embedded catalog.
    pub async fn bootstrap() -> Result<Arc<Self>> {
        let embedded = include_str!("default.json");
        let mut catalog = Self::from_str(embedded)?;

        if let Err(e) = catalog.try_load_local_cache().await {
            debug!(
                error = %e,
                "Local catalog cache unavailable, continuing with embedded defaults"
            );
        }

        if let Ok(url) = std::env::var("IRVIN_PROVIDER_CATALOG_URL") {
            let trimmed = url.trim();
            if !trimmed.is_empty() {
                catalog.source_url = Some(trimmed.to_string());
                match catalog.fetch_and_merge(trimmed).await {
                    Ok(true) => info!("Remote catalog loaded from {}", trimmed),
                    Ok(false) => info!("Remote catalog unchanged (ETag 304)"),
                    Err(e) => warn!(
                        "Remote catalog unavailable, using local state: {}",
                        e
                    ),
                }
            }
        }

        Ok(Arc::new(catalog))
    }

    /// Build a catalog from a raw JSON string. This is the entry point
    /// used by `bootstrap` and by tests that want to exercise specific
    /// catalog payloads. The JSON is parsed into a `RemoteCatalog`,
    /// validated through the loader module, and indexed into the
    /// in-memory provider map.
    pub fn from_str(json: &str) -> Result<Self> {
        let remote_catalog: RemoteCatalog = serde_json::from_str(json)
            .context("Failed to parse catalog JSON")?;

        validate_catalog(&remote_catalog)?;

        let providers = Self::index_providers(remote_catalog.providers)?;

        let local_cache = dirs::home_dir()
            .map(|h| h.join(".irvin").join(LOCAL_CACHE_FILENAME))
            .unwrap_or_else(|| {
                PathBuf::from("/tmp").join(LOCAL_CACHE_FILENAME)
            });

        let http_timeout_secs = (remote_catalog.defaults.request_timeout_secs as u64)
            .min(MAX_HTTP_TIMEOUT_SECS);

        Ok(Self {
            providers: RwLock::new(providers),
            source_url: None,
            local_cache,
            etag: RwLock::new(None),
            refresh_interval: Duration::from_secs(
                remote_catalog.defaults.refresh_interval_hours as u64 * 3600,
            ),
            client: reqwest::ClientBuilder::new()
                .timeout(Duration::from_secs(http_timeout_secs))
                .build()
                .context("Failed to build HTTP client for catalog")?,
        })
    }

    /// Build a catalog directly from a list of provider definitions,
    /// bypassing the JSON layer entirely. Used by tests and by callers
    /// that want to construct a custom catalog in-memory (for example,
    /// the registry's fallback path when `bootstrap` fails).
    pub fn from_definitions(providers: Vec<ProviderDefinition>) -> Result<Self> {
        let remote = RemoteCatalog {
            schema_version: 1,
            updated_at: String::new(),
            signature: None,
            defaults: CatalogDefaults {
                refresh_interval_hours: 24,
                request_timeout_secs: 30,
                max_retries: 3,
                stream_done_markers: HashMap::new(),
            },
            providers,
        };
        validate_catalog(&remote)?;
        let indexed = Self::index_providers(remote.providers)?;
        let local_cache = dirs::home_dir()
            .map(|h| h.join(".irvin").join(LOCAL_CACHE_FILENAME))
            .unwrap_or_else(|| {
                PathBuf::from("/tmp").join(LOCAL_CACHE_FILENAME)
            });
        Ok(Self {
            providers: RwLock::new(indexed),
            source_url: None,
            local_cache,
            etag: RwLock::new(None),
            refresh_interval: Duration::from_secs(24 * 3600),
            client: reqwest::ClientBuilder::new()
                .timeout(Duration::from_secs(MAX_HTTP_TIMEOUT_SECS))
                .build()
                .context("Failed to build HTTP client for catalog")?,
        })
    }

    /// Index a list of validated provider definitions into the internal
    /// lookup map. Disabled providers are filtered out here so the
    /// registry never sees them; duplicate IDs are rejected to fail
    /// fast on malformed catalogs.
    fn index_providers(
        providers: Vec<ProviderDefinition>,
    ) -> Result<HashMap<String, Arc<ProviderDefinition>>> {
        let mut map = HashMap::with_capacity(providers.len());
        for provider in providers {
            if !provider.enabled {
                continue;
            }
            if map.contains_key(&provider.id) {
                anyhow::bail!(
                    "Duplicate enabled provider id in catalog: '{}'",
                    provider.id
                );
            }
            map.insert(provider.id.clone(), Arc::new(provider));
        }
        Ok(map)
    }

    /// Attempt to overlay the local cache on top of the current catalog.
    /// A missing or malformed cache is not an error; the caller keeps
    /// whatever it had before. A valid cache replaces the active map.
    async fn try_load_local_cache(&mut self) -> Result<()> {
        if !self.local_cache.exists() {
            return Ok(());
        }
        let bytes = tokio::fs::read(&self.local_cache)
            .await
            .with_context(|| {
                format!("Failed to read local cache at {:?}", self.local_cache)
            })?;
        let cached: RemoteCatalog = serde_json::from_slice(&bytes).with_context(|| {
            format!("Failed to parse local cache at {:?}", self.local_cache)
        })?;
        validate_catalog(&cached)?;
        let indexed = Self::index_providers(cached.providers)?;
        *self.providers.write() = indexed;
        debug!("Loaded {} providers from local cache", self.providers.read().len());
        Ok(())
    }

    /// Fetch the catalog from a remote URL and merge it into the active
    /// state. Returns `true` when the catalog was updated and `false`
    /// when the server replied with a 304 Not Modified. Any validation
    /// or network failure leaves the active state untouched.
    async fn fetch_and_merge(&self, url: &str) -> Result<bool> {
        let mut req = self
            .client
            .get(url)
            .timeout(Duration::from_secs(REMOTE_FETCH_TIMEOUT_SECS));

        if let Some(etag) = self.etag.read().clone() {
            req = req.header("If-None-Match", etag);
        }

        let resp = req.send().await.context("HTTP request failed")?;

        if resp.status() == reqwest::StatusCode::NOT_MODIFIED {
            return Ok(false);
        }

        if !resp.status().is_success() {
            anyhow::bail!("HTTP {}", resp.status());
        }

        let new_etag = resp
            .headers()
            .get(reqwest::header::ETAG)
            .and_then(|v| v.to_str().ok())
            .map(String::from);

        let bytes = resp.bytes().await.context("Failed to read response body")?;

        let new_catalog: RemoteCatalog = serde_json::from_slice(&bytes)
            .context("Failed to parse remote catalog JSON")?;

        validate_catalog(&new_catalog)?;

        let new_providers = Self::index_providers(new_catalog.providers)?;
        *self.providers.write() = new_providers;
        *self.etag.write() = new_etag;

        if let Some(parent) = self.local_cache.parent() {
            let _ = tokio::fs::create_dir_all(parent).await;
        }
        if let Err(e) = tokio::fs::write(&self.local_cache, &bytes).await {
            warn!(
                error = %e,
                path = %self.local_cache.display(),
                "Failed to persist remote catalog to local cache"
            );
        }

        Ok(true)
    }

    /// Look up a provider definition by its catalog id. Returns `None`
    /// when the provider does not exist or is disabled.
    pub fn get(&self, id: &str) -> Option<Arc<ProviderDefinition>> {
        self.providers.read().get(id).cloned()
    }

    /// Return every enabled provider definition sorted by ascending
    /// priority, which is the order the smart router uses when scoring
    /// candidates that are otherwise tied.
    pub fn all_enabled(&self) -> Vec<Arc<ProviderDefinition>> {
        let mut v: Vec<_> = self
            .providers
            .read()
            .values()
            .filter(|p| p.enabled)
            .cloned()
            .collect();
        v.sort_by_key(|p| p.priority);
        v
    }

    /// Return every registered provider id, in no particular order.
    /// Useful for diagnostics and for the registry's fallback path.
    pub fn list_provider_ids(&self) -> Vec<String> {
        self.providers.read().keys().cloned().collect()
    }

    /// Spawn a background task that periodically refreshes the catalog
    /// from the configured remote URL. The task exits cleanly when the
    /// supplied cancellation token fires. If no remote URL has been set
    /// the loop still runs but does nothing on each tick, which keeps
    /// the engine's wiring uniform.
    pub fn spawn_refresh_loop(self: Arc<Self>, cancel: CancellationToken) {
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(self.refresh_interval);
            interval.tick().await;

            loop {
                tokio::select! {
                    _ = interval.tick() => {
                        if let Some(url) = &self.source_url {
                            if let Err(e) = self.fetch_and_merge(url).await {
                                warn!(url = %url, error = %e, "Catalog refresh failed");
                            }
                        }
                    }
                    _ = cancel.cancelled() => {
                        debug!("Catalog refresh loop cancelled");
                        break;
                    }
                }
            }
        });
    }

    /// Force an immediate refresh from the configured remote source.
    /// Returns `true` when the catalog was updated, `false` when there
    /// is no remote URL configured or the server replied with a 304.
    pub async fn refresh(&self) -> Result<bool> {
        if let Some(url) = &self.source_url {
            return self.fetch_and_merge(url).await;
        }
        Ok(false)
    }

    /// Number of currently indexed (enabled) providers.
    #[must_use]
    pub fn provider_count(&self) -> usize {
        self.providers.read().len()
    }

    /// Borrow the path of the local cache file. Exposed for diagnostics
    /// and for tests that need to seed or inspect the cache.
    #[must_use]
    pub fn local_cache_path(&self) -> &PathBuf {
        &self.local_cache
    }
}

impl Default for ProviderCatalog {
    fn default() -> Self {
        let embedded = include_str!("default.json");
        Self::from_str(embedded).expect("embedded default.json must be valid")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{
        AuthConfig, CatalogDefaults, ChatOverrides, ModelDefinition, ProtocolKind,
        ProviderDefinition, RemoteCatalog,
    };

    /// Minimal valid provider definition for tests. Uses
    /// `AuthConfig::None` so the provider can be constructed without
    /// touching the keyring or the environment.
    fn sample_provider(id: &str) -> ProviderDefinition {
        ProviderDefinition {
            id: id.to_string(),
            name: format!("Provider {}", id),
            protocol: ProtocolKind::OpenAiCompatible,
            enabled: true,
            priority: 10,
            base_url: "https://api.example.com/v1".to_string(),
            base_url_env: None,
            endpoint_path: "/chat/completions".to_string(),
            stream_endpoint_path: None,
            list_models_endpoint: None,
            auth: AuthConfig::None,
            default_headers: HashMap::new(),
            chat_overrides: ChatOverrides::default(),
            models: vec![ModelDefinition {
                id: format!("{}-model", id),
                name: format!("{} Model", id),
                aliases: Vec::new(),
                max_context: 8_000,
                max_output: 1_000,
                supports_tools: true,
                supports_streaming: true,
                supports_vision: false,
                supports_web_search: false,
                input_cost_per_1m: 0.5,
                output_cost_per_1m: 1.5,
                cache_read_cost_per_1m: None,
                cache_write_cost_per_1m: None,
                knowledge_cutoff: None,
                release_date: None,
                deprecated: None,
            }],
            dynamic_models: None,
            custom_method: None,
            custom_body_template: None,
            custom_content_type: None,
            custom_headers: Vec::new(),
            custom_timeout_secs: None,
            custom_stream_default: None,
            custom_content_path: None,
            custom_stream_content_path: None,
            custom_raw_text_sse: false,
        }
    }

    fn minimal_remote(providers: Vec<ProviderDefinition>) -> RemoteCatalog {
        RemoteCatalog {
            schema_version: 1,
            updated_at: "2026-10-17T00:00:00Z".to_string(),
            signature: None,
            defaults: CatalogDefaults {
                refresh_interval_hours: 24,
                request_timeout_secs: 30,
                max_retries: 3,
                stream_done_markers: HashMap::new(),
            },
            providers,
        }
    }

    #[test]
    fn from_str_parses_embedded_default_catalog() {
        let json = include_str!("default.json");
        let catalog = ProviderCatalog::from_str(json).unwrap();
        assert!(
            !catalog.all_enabled().is_empty(),
            "embedded default.json must contain at least one enabled provider"
        );
    }

    #[test]
    fn from_str_rejects_invalid_json() {
        let err = ProviderCatalog::from_str("{ not valid json").unwrap_err();
        assert!(
            err.to_string().contains("Failed to parse catalog JSON"),
            "error must mention JSON parse failure, got: {}",
            err
        );
    }

    #[test]
    fn from_str_rejects_unsupported_schema_version() {
        let mut remote = minimal_remote(vec![sample_provider("openai")]);
        remote.schema_version = 99;
        let json = serde_json::to_string(&remote).unwrap();
        let err = ProviderCatalog::from_str(&json).unwrap_err();
        assert!(
            err.to_string().contains("schema_version"),
            "error must mention schema_version, got: {}",
            err
        );
    }

    #[test]
    fn from_str_rejects_empty_providers_list() {
        let remote = minimal_remote(vec![]);
        let json = serde_json::to_string(&remote).unwrap();
        let err = ProviderCatalog::from_str(&json).unwrap_err();
        assert!(
            err.to_string().contains("at least one provider"),
            "error must mention empty providers, got: {}",
            err
        );
    }

    #[test]
    fn from_definitions_indexes_enabled_providers() {
        let a = sample_provider("openai");
        let mut b = sample_provider("anthropic");
        b.priority = 5;
        let mut c = sample_provider("disabled");
        c.enabled = false;

        let catalog =
            ProviderCatalog::from_definitions(vec![a, b, c]).expect("must build");

        assert_eq!(catalog.provider_count(), 2);
        assert!(catalog.get("openai").is_some());
        assert!(catalog.get("anthropic").is_some());
        assert!(
            catalog.get("disabled").is_none(),
            "disabled providers must not be indexed"
        );
    }

    #[test]
    fn from_definitions_rejects_duplicate_ids() {
        let a = sample_provider("openai");
        let b = sample_provider("openai");
        let err = ProviderCatalog::from_definitions(vec![a, b]).unwrap_err();
        assert!(
            err.to_string().contains("Duplicate"),
            "error must mention duplicate, got: {}",
            err
        );
    }

    #[test]
    fn all_enabled_returns_sorted_by_priority() {
        let mut a = sample_provider("low-priority");
        a.priority = 100;
        let mut b = sample_provider("high-priority");
        b.priority = 1;
        let mut c = sample_provider("medium-priority");
        c.priority = 50;

        let catalog =
            ProviderCatalog::from_definitions(vec![a, b, c]).expect("must build");

        let ids: Vec<String> = catalog
            .all_enabled()
            .iter()
            .map(|p| p.id.clone())
            .collect();
        assert_eq!(
            ids,
            vec![
                "high-priority".to_string(),
                "medium-priority".to_string(),
                "low-priority".to_string(),
            ]
        );
    }

    #[test]
    fn list_provider_ids_returns_all_indexed_ids() {
        let catalog = ProviderCatalog::from_definitions(vec![
            sample_provider("openai"),
            sample_provider("anthropic"),
        ])
        .expect("must build");

        let mut ids = catalog.list_provider_ids();
        ids.sort();
        assert_eq!(ids, vec!["anthropic", "openai"]);
    }

    #[test]
    fn get_returns_none_for_unknown_provider() {
        let catalog =
            ProviderCatalog::from_definitions(vec![sample_provider("openai")])
                .expect("must build");
        assert!(catalog.get("does-not-exist").is_none());
    }

    #[test]
    fn get_returns_arc_with_shared_ownership() {
        let catalog =
            ProviderCatalog::from_definitions(vec![sample_provider("openai")])
                .expect("must build");
        let a = catalog.get("openai").expect("must exist");
        let b = catalog.get("openai").expect("must exist");
        assert!(Arc::ptr_eq(&a, &b), "two get() calls must return the same Arc");
    }

    #[test]
    fn default_impl_uses_embedded_catalog() {
        let catalog = ProviderCatalog::default();
        assert!(
            catalog.provider_count() > 0,
            "default catalog must have at least one provider"
        );
    }

    #[test]
    fn provider_count_matches_indexed_enabled_providers() {
        let mut disabled = sample_provider("disabled");
        disabled.enabled = false;
        let catalog = ProviderCatalog::from_definitions(vec![
            sample_provider("a"),
            sample_provider("b"),
            disabled,
        ])
        .expect("must build");
        assert_eq!(catalog.provider_count(), 2);
    }

    #[test]
    fn local_cache_path_is_under_irvin_home() {
        let catalog = ProviderCatalog::default();
        let path = catalog.local_cache_path();
        let path_str = path.to_string_lossy();
        assert!(
            path_str.contains(".irvin"),
            "cache path must live under ~/.irvin, got: {}",
            path_str
        );
        assert!(
            path_str.ends_with(LOCAL_CACHE_FILENAME),
            "cache filename must match constant, got: {}",
            path_str
        );
    }

    #[tokio::test]
    async fn bootstrap_returns_embedded_catalog_when_no_url_set() {
        // Ensure the env var is not set in this process.
        std::env::remove_var("IRVIN_PROVIDER_CATALOG_URL");

        let catalog = ProviderCatalog::bootstrap().await.expect("bootstrap");
        assert!(
            catalog.provider_count() > 0,
            "bootstrap must produce a non-empty catalog"
        );
    }

    #[tokio::test]
    async fn bootstrap_handles_unreachable_remote_gracefully() {
        // Point the URL at an unreachable host; bootstrap must not fail.
        std::env::set_var(
            "IRVIN_PROVIDER_CATALOG_URL",
            "http://127.0.0.1:1/definitely-not-there",
        );
        let catalog = ProviderCatalog::bootstrap().await.expect("bootstrap must not fail");
        assert!(
            catalog.provider_count() > 0,
            "bootstrap must fall back to embedded on network failure"
        );
        std::env::remove_var("IRVIN_PROVIDER_CATALOG_URL");
    }

    #[tokio::test]
    async fn bootstrap_ignores_empty_url_env_var() {
        std::env::set_var("IRVIN_PROVIDER_CATALOG_URL", "   ");
        let catalog = ProviderCatalog::bootstrap().await.expect("bootstrap");
        assert!(
            catalog.provider_count() > 0,
            "whitespace-only URL must be treated as unset"
        );
        std::env::remove_var("IRVIN_PROVIDER_CATALOG_URL");
    }

    #[tokio::test]
    async fn refresh_returns_false_when_no_remote_configured() {
        let catalog =
            ProviderCatalog::from_definitions(vec![sample_provider("openai")])
                .expect("must build");
        let result = catalog.refresh().await.expect("refresh");
        assert!(
            !result,
            "refresh with no remote URL must report no update"
        );
    }

    #[tokio::test]
    async fn try_load_local_cache_succeeds_when_file_missing() {
        let mut catalog =
            ProviderCatalog::from_definitions(vec![sample_provider("openai")])
                .expect("must build");
        // Point the cache path at a file that does not exist.
        catalog.local_cache =
            std::env::temp_dir().join("irvin-test-missing-cache.json");
        let _ = std::fs::remove_file(&catalog.local_cache);
        assert!(catalog.try_load_local_cache().await.is_ok());
        assert_eq!(catalog.provider_count(), 1);
    }

    #[tokio::test]
    async fn try_load_local_cache_overlays_valid_cache() {
        let dir = tempfile::TempDir::new().unwrap();
        let cache_path = dir.path().join(LOCAL_CACHE_FILENAME);

        let remote = minimal_remote(vec![
            sample_provider("cached-provider"),
            sample_provider("another-cached"),
        ]);
        let json = serde_json::to_vec(&remote).unwrap();
        std::fs::write(&cache_path, &json).unwrap();

        let mut catalog =
            ProviderCatalog::from_definitions(vec![sample_provider("openai")])
                .expect("must build");
        catalog.local_cache = cache_path;
        catalog.try_load_local_cache().await.expect("cache load");

        assert_eq!(catalog.provider_count(), 2);
        assert!(catalog.get("cached-provider").is_some());
        assert!(catalog.get("another-cached").is_some());
        assert!(
            catalog.get("openai").is_none(),
            "cache load must replace the existing map, not merge"
        );
    }

    #[tokio::test]
    async fn try_load_local_cache_ignores_invalid_json() {
        let dir = tempfile::TempDir::new().unwrap();
        let cache_path = dir.path().join(LOCAL_CACHE_FILENAME);
        std::fs::write(&cache_path, b"{ not valid json").unwrap();

        let mut catalog =
            ProviderCatalog::from_definitions(vec![sample_provider("openai")])
                .expect("must build");
        catalog.local_cache = cache_path;
        let _ = catalog.try_load_local_cache().await;

        assert_eq!(
            catalog.provider_count(),
            1,
            "invalid cache must leave the original map untouched"
        );
        assert!(catalog.get("openai").is_some());
    }

    #[tokio::test]
    async fn try_load_local_cache_rejects_invalid_schema_in_cache() {
        let dir = tempfile::TempDir::new().unwrap();
        let cache_path = dir.path().join(LOCAL_CACHE_FILENAME);
        let mut remote = minimal_remote(vec![sample_provider("openai")]);
        remote.schema_version = 99;
        std::fs::write(&cache_path, serde_json::to_vec(&remote).unwrap()).unwrap();

        let mut catalog =
            ProviderCatalog::from_definitions(vec![sample_provider("original")])
                .expect("must build");
        catalog.local_cache = cache_path;
        let result = catalog.try_load_local_cache().await;
        assert!(result.is_err(), "invalid schema in cache must be rejected");
        assert_eq!(catalog.provider_count(), 1);
        assert!(catalog.get("original").is_some());
    }
}
