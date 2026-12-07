//! Proxy management for outbound LLM API requests.
//!
//! The proxy subsystem sits between the provider layer and reqwest,
//! selecting the best proxy for each request based on a configurable
//! precedence chain: per-provider overrides first, then the round-robin
//! proxy pool, then the global default URL, and finally the standard
//! `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` environment variables that
//! reqwest picks up automatically when no explicit proxy is set.
//!
//! When every configured proxy fails to build (for example because the
//! URL is malformed), the manager falls back to a direct connection so
//! the provider can still reach the upstream API. This behaviour is
//! controlled by the `fallback_direct` flag and defaults to `true`.

use anyhow::{Context, Result};
use reqwest::{Client, Proxy};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tracing::{debug, warn};

/// Configuration for a single proxy endpoint. The URL may carry embedded
/// credentials (for example `socks5://user:pass@host:port`) or they may
/// be supplied through the separate `username` and `password` fields when
/// the URL is sourced from an environment that strips credentials.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyConfig {
    /// Proxy URL including the scheme (`socks5://`, `http://`, `https://`).
    pub url: String,
    /// Optional username for basic authentication, used when the URL does
    /// not carry credentials.
    pub username: Option<String>,
    /// Optional password for basic authentication.
    pub password: Option<String>,
    /// Whether this proxy is eligible for selection. Disabled entries are
    /// skipped by both the pool rotator and the health checker.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// TCP connection timeout used when verifying that the proxy is
    /// reachable. Expressed in seconds.
    #[serde(default = "default_health_timeout")]
    pub health_timeout_secs: u64,
}

fn default_true() -> bool {
    true
}

fn default_health_timeout() -> u64 {
    5
}

/// Top-level proxy configuration as it appears in the serializable
/// `LLMConfig`. The fields map directly to the precedence chain
/// described at the module level.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalProxyConfig {
    /// Global default proxy URL applied when neither a per-provider
    /// override nor a pool entry matches.
    pub url: Option<String>,
    /// Ordered list of proxies eligible for round-robin rotation. Only
    /// entries with `enabled = true` participate in selection.
    #[serde(default)]
    pub pool: Vec<ProxyConfig>,
    /// When `true` and the pool has more than one enabled entry, each
    /// request picks the next proxy in the rotation. When `false` the
    /// first enabled entry is always used.
    #[serde(default)]
    pub rotate: bool,
    /// Per-provider overrides keyed by provider id (lower-cased). An
    /// override with `enabled = false` is treated as "explicitly no
    /// proxy for this provider" and short-circuits the rest of the
    /// chain.
    #[serde(default)]
    pub overrides: HashMap<String, ProxyConfig>,
    /// When `true`, a proxy that fails to build is silently replaced
    /// with a direct connection. When `false`, the build error
    /// propagates to the caller.
    #[serde(default = "default_true")]
    pub fallback_direct: bool,
}

impl Default for GlobalProxyConfig {
    fn default() -> Self {
        Self {
            url: None,
            pool: Vec::new(),
            rotate: false,
            overrides: HashMap::new(),
            fallback_direct: true,
        }
    }
}

/// Stateful proxy selector. The manager is cheap to clone (every heavy
/// field is behind an `Arc` or atomic) and is shared across all
/// providers built from the same registry.
#[derive(Debug)]
pub struct ProxyManager {
    config: GlobalProxyConfig,
    rotation_index: AtomicUsize,
}

impl ProxyManager {
    /// Build a manager from an explicit configuration.
    pub fn new(config: GlobalProxyConfig) -> Self {
        debug!(
            pool_size = config.pool.len(),
            overrides = config.overrides.len(),
            rotate = config.rotate,
            fallback_direct = config.fallback_direct,
            "ProxyManager initialized"
        );
        Self {
            config,
            rotation_index: AtomicUsize::new(0),
        }
    }

    /// Build a manager that reads its configuration from environment
    /// variables. Equivalent to `from_env_with` using `std::env::var`.
    pub fn from_env() -> Self {
        Self::from_env_with(|name| std::env::var(name).ok())
    }

    /// Build a manager that reads its configuration through an injected
    /// lookup function. This entry point exists so tests can supply a
    /// deterministic environment without mutating process-wide state.
    pub fn from_env_with<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut config = GlobalProxyConfig::default();
        let candidates = [
            "IRVIN_PROXY_URL",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ];
        for name in &candidates {
            if let Some(value) = lookup(name) {
                let trimmed = value.trim();
                if !trimmed.is_empty() {
                    config.url = Some(trimmed.to_string());
                    break;
                }
            }
        }
        Self::new(config)
    }

    /// Build a reqwest `Client` configured with the proxy that the
    /// precedence chain selects for `provider_name`. The method is
    /// synchronous because proxy selection does not require I/O; the
    /// only async-looking piece (rotation) is a lock-free atomic
    /// increment.
    pub fn build_client(
        &self,
        provider_name: &str,
        timeout: Duration,
    ) -> Result<Client> {
        let proxy_config = self.select_proxy(provider_name);

        let connect_timeout = Duration::from_secs(30)
            .min(timeout.max(Duration::from_secs(10)));

        let mut builder = Client::builder()
            .connect_timeout(connect_timeout)
            .timeout(timeout)
            .pool_max_idle_per_host(10)
            .pool_idle_timeout(Duration::from_secs(90))
            .tcp_keepalive(Duration::from_secs(30))
            .tcp_nodelay(true)
            .hickory_dns(true)
            .user_agent(format!("irvin/{}", env!("CARGO_PKG_VERSION")));

        match proxy_config {
            Some(config) => match Self::build_reqwest_proxy(&config) {
                Ok(reqwest_proxy) => {
                    builder = builder.proxy(reqwest_proxy);
                    debug!(
                        provider = provider_name,
                        proxy = %config.url,
                        "Using proxy for LLM requests"
                    );
                }
                Err(e) => {
                    warn!(
                        provider = provider_name,
                        error = %e,
                        "Failed to configure proxy"
                    );
                    if !self.config.fallback_direct {
                        return Err(anyhow::anyhow!(
                            "Proxy configuration failed and fallback_direct is disabled: {}",
                            e
                        ));
                    }
                }
            },
            None => {
                debug!(
                    provider = provider_name,
                    "No explicit proxy configured; reqwest will honour system env vars"
                );
            }
        }

        builder.build().context("Failed to build HTTP client")
    }

    /// Select the proxy that should be used for a given provider. The
    /// precedence chain is:
    ///
    /// 1. Per-provider override when present and enabled.
    /// 2. The next entry in the round-robin pool (or the first when
    ///    rotation is disabled).
    /// 3. The global default URL wrapped in a synthetic `ProxyConfig`.
    /// 4. `None`, which leaves reqwest free to honour the standard
    ///    `HTTPS_PROXY` / `HTTP_PROXY` environment variables.
    fn select_proxy(&self, provider_name: &str) -> Option<ProxyConfig> {
        if let Some(override_config) = self.config.overrides.get(provider_name) {
            if override_config.enabled {
                debug!(
                    provider = provider_name,
                    proxy = %override_config.url,
                    "Using per-provider proxy override"
                );
                return Some(override_config.clone());
            }
            debug!(
                provider = provider_name,
                "Per-provider override present but disabled, skipping"
            );
            return None;
        }

        let enabled_pool: Vec<&ProxyConfig> =
            self.config.pool.iter().filter(|p| p.enabled).collect();

        if !enabled_pool.is_empty() {
            let selected = if self.config.rotate && enabled_pool.len() > 1 {
                let idx = self.rotation_index.fetch_add(1, Ordering::Relaxed)
                    % enabled_pool.len();
                debug!(
                    provider = provider_name,
                    index = idx,
                    total = enabled_pool.len(),
                    "Rotating proxy pool"
                );
                idx
            } else {
                0
            };
            return Some(enabled_pool[selected].clone());
        }

        if let Some(url) = &self.config.url {
            return Some(ProxyConfig {
                url: url.clone(),
                username: None,
                password: None,
                enabled: true,
                health_timeout_secs: default_health_timeout(),
            });
        }

        None
    }

    /// Translate a `ProxyConfig` into a reqwest `Proxy`, applying basic
    /// authentication when credentials are supplied out-of-band.
    fn build_reqwest_proxy(config: &ProxyConfig) -> Result<Proxy> {
        let url = if config.url.contains("://") {
            config.url.clone()
        } else {
            format!("http://{}", config.url)
        };
        let mut proxy = Proxy::all(&url)
            .with_context(|| format!("Invalid proxy URL: {}", url))?;
        if let (Some(user), Some(pass)) = (&config.username, &config.password) {
            proxy = proxy.basic_auth(user, pass);
        }
        Ok(proxy)
    }

    /// Verify that a proxy is reachable by opening an HTTP request
    /// through it within the configured timeout.
    pub async fn health_check(&self, proxy_config: &ProxyConfig) -> Result<bool> {
        let proxy = Self::build_reqwest_proxy(proxy_config)?;
        let client = Client::builder()
            .proxy(proxy)
            .timeout(Duration::from_secs(proxy_config.health_timeout_secs))
            .connect_timeout(Duration::from_secs(proxy_config.health_timeout_secs))
            .build()
            .context("Failed to build health check client")?;

        match client.get("https://httpbin.org/get").send().await {
            Ok(response) => {
                let healthy = response.status().is_success();
                debug!(
                    proxy = %proxy_config.url,
                    healthy = healthy,
                    status = %response.status(),
                    "Proxy health check completed"
                );
                Ok(healthy)
            }
            Err(e) => {
                debug!(
                    proxy = %proxy_config.url,
                    error = %e,
                    "Proxy health check failed"
                );
                Ok(false)
            }
        }
    }

    /// Return the number of distinct proxy endpoints configured,
    /// including the global default URL and per-provider overrides.
    pub fn proxy_count(&self) -> usize {
        let global = if self.config.url.is_some() { 1 } else { 0 };
        let pool = self.config.pool.iter().filter(|p| p.enabled).count();
        let overrides = self.config.overrides.values().filter(|p| p.enabled).count();
        global + pool + overrides
    }

    /// Return `true` when at least one proxy endpoint is configured.
    pub fn has_proxy(&self) -> bool {
        self.proxy_count() > 0
    }

    /// Borrow the underlying configuration. Useful for diagnostics and
    /// for the engine layer when it needs to serialise the proxy setup
    /// alongside the rest of the provider config.
    #[must_use]
    pub fn config(&self) -> &GlobalProxyConfig {
        &self.config
    }
}

impl Default for ProxyManager {
    fn default() -> Self {
        Self::from_env()
    }
}

impl Clone for ProxyManager {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            rotation_index: AtomicUsize::new(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn socks5_proxy(url: &str) -> ProxyConfig {
        ProxyConfig {
            url: url.to_string(),
            username: None,
            password: None,
            enabled: true,
            health_timeout_secs: 5,
        }
    }

    fn disabled_proxy(url: &str) -> ProxyConfig {
        ProxyConfig {
            url: url.to_string(),
            username: None,
            password: None,
            enabled: false,
            health_timeout_secs: 5,
        }
    }

    #[test]
    fn proxy_config_defaults_are_sane() {
        let config = socks5_proxy("socks5://localhost:1080");
        assert!(config.enabled);
        assert_eq!(config.health_timeout_secs, 5);
    }

    #[test]
    fn global_proxy_config_default_is_empty() {
        let config = GlobalProxyConfig::default();
        assert!(config.url.is_none());
        assert!(config.pool.is_empty());
        assert!(config.overrides.is_empty());
        assert!(!config.rotate);
        assert!(config.fallback_direct);
    }

    #[test]
    fn from_env_picks_irvin_proxy_url_first() {
        let manager = ProxyManager::from_env_with(|name| match name {
            "IRVIN_PROXY_URL" => Some("socks5://irvin-proxy:1080".to_string()),
            "HTTPS_PROXY" => Some("http://should-be-ignored:8080".to_string()),
            _ => None,
        });
        assert!(manager.has_proxy());
        assert_eq!(
            manager.config().url.as_deref(),
            Some("socks5://irvin-proxy:1080")
        );
    }

    #[test]
    fn from_env_falls_through_to_https_proxy() {
        let manager = ProxyManager::from_env_with(|name| match name {
            "HTTPS_PROXY" => Some("http://env-proxy:8080".to_string()),
            _ => None,
        });
        assert!(manager.has_proxy());
        assert_eq!(
            manager.config().url.as_deref(),
            Some("http://env-proxy:8080")
        );
    }

    #[test]
    fn from_env_ignores_empty_and_whitespace_values() {
        let manager = ProxyManager::from_env_with(|name| match name {
            "IRVIN_PROXY_URL" => Some("   ".to_string()),
            "HTTPS_PROXY" => Some(String::new()),
            "https_proxy" => Some("http://fallback:8080".to_string()),
            _ => None,
        });
        assert_eq!(
            manager.config().url.as_deref(),
            Some("http://fallback:8080")
        );
    }

    #[test]
    fn from_env_returns_empty_config_when_nothing_set() {
        let manager = ProxyManager::from_env_with(|_| None);
        assert!(!manager.has_proxy());
        assert!(manager.config().url.is_none());
    }

    #[test]
    fn select_proxy_prefers_override_over_pool_and_global() {
        let mut overrides = HashMap::new();
        overrides.insert(
            "anthropic".to_string(),
            socks5_proxy("socks5://anthropic-only:1080"),
        );
        let config = GlobalProxyConfig {
            url: Some("http://global-default:8080".to_string()),
            pool: vec![socks5_proxy("socks5://pool-one:1080")],
            rotate: false,
            overrides,
            fallback_direct: true,
        };
        let manager = ProxyManager::new(config);

        let selected = manager.select_proxy("anthropic").unwrap();
        assert_eq!(selected.url, "socks5://anthropic-only:1080");
    }

    #[test]
    fn select_proxy_disabled_override_short_circuits_to_none() {
        let mut overrides = HashMap::new();
        overrides.insert(
            "anthropic".to_string(),
            disabled_proxy("socks5://anthropic-disabled:1080"),
        );
        let config = GlobalProxyConfig {
            url: Some("http://global-default:8080".to_string()),
            pool: vec![socks5_proxy("socks5://pool-one:1080")],
            rotate: false,
            overrides,
            fallback_direct: true,
        };
        let manager = ProxyManager::new(config);

        assert!(
            manager.select_proxy("anthropic").is_none(),
            "disabled override must block the rest of the chain"
        );
    }

    #[test]
    fn select_proxy_uses_pool_when_no_override() {
        let config = GlobalProxyConfig {
            url: None,
            pool: vec![socks5_proxy("socks5://pool-one:1080")],
            rotate: false,
            overrides: HashMap::new(),
            fallback_direct: true,
        };
        let manager = ProxyManager::new(config);

        let selected = manager.select_proxy("openai").unwrap();
        assert_eq!(selected.url, "socks5://pool-one:1080");
    }

    #[test]
    fn select_proxy_skips_disabled_pool_entries() {
        let config = GlobalProxyConfig {
            url: None,
            pool: vec![
                disabled_proxy("socks5://disabled:1080"),
                socks5_proxy("socks5://enabled:1080"),
            ],
            rotate: false,
            overrides: HashMap::new(),
            fallback_direct: true,
        };
        let manager = ProxyManager::new(config);

        let selected = manager.select_proxy("openai").unwrap();
        assert_eq!(selected.url, "socks5://enabled:1080");
    }

    #[test]
    fn select_proxy_rotates_round_robin_across_pool() {
        let config = GlobalProxyConfig {
            url: None,
            pool: vec![
                socks5_proxy("socks5://p1:1080"),
                socks5_proxy("socks5://p2:1080"),
                socks5_proxy("socks5://p3:1080"),
            ],
            rotate: true,
            overrides: HashMap::new(),
            fallback_direct: true,
        };
        let manager = ProxyManager::new(config);

        let first = manager.select_proxy("openai").unwrap();
        let second = manager.select_proxy("openai").unwrap();
        let third = manager.select_proxy("openai").unwrap();
        let fourth = manager.select_proxy("openai").unwrap();

        assert_eq!(first.url, "socks5://p1:1080");
        assert_eq!(second.url, "socks5://p2:1080");
        assert_eq!(third.url, "socks5://p3:1080");
        assert_eq!(
            fourth.url, "socks5://p1:1080",
            "rotation must wrap around"
        );
    }

    #[test]
    fn select_proxy_does_not_rotate_with_single_entry() {
        let config = GlobalProxyConfig {
            url: None,
            pool: vec![socks5_proxy("socks5://only-one:1080")],
            rotate: true,
            overrides: HashMap::new(),
            fallback_direct: true,
        };
        let manager = ProxyManager::new(config);

        let a = manager.select_proxy("openai").unwrap();
        let b = manager.select_proxy("openai").unwrap();
        assert_eq!(a.url, "socks5://only-one:1080");
        assert_eq!(b.url, "socks5://only-one:1080");
    }

    #[test]
    fn select_proxy_falls_back_to_global_url_when_pool_empty() {
        let config = GlobalProxyConfig {
            url: Some("socks5://global:1080".to_string()),
            pool: vec![],
            rotate: false,
            overrides: HashMap::new(),
            fallback_direct: true,
        };
        let manager = ProxyManager::new(config);

        let selected = manager.select_proxy("openai").unwrap();
        assert_eq!(selected.url, "socks5://global:1080");
        assert!(selected.enabled);
    }

    #[test]
    fn select_proxy_returns_none_when_nothing_configured() {
        let config = GlobalProxyConfig::default();
        let manager = ProxyManager::new(config);
        assert!(manager.select_proxy("openai").is_none());
    }

    #[test]
    fn build_reqwest_proxy_accepts_socks5_url() {
        let config = socks5_proxy("socks5://host:1080");
        let proxy = ProxyManager::build_reqwest_proxy(&config);
        assert!(proxy.is_ok());
    }

    #[test]
    fn build_reqwest_proxy_accepts_http_url() {
        let config = socks5_proxy("http://host:8080");
        let proxy = ProxyManager::build_reqwest_proxy(&config);
        assert!(proxy.is_ok());
    }

    #[test]
    fn build_reqwest_proxy_prepends_http_when_scheme_missing() {
        let config = socks5_proxy("host:8080");
        let proxy = ProxyManager::build_reqwest_proxy(&config);
        assert!(proxy.is_ok());
    }

    #[test]
    fn build_reqwest_proxy_applies_basic_auth_when_provided() {
        let mut config = socks5_proxy("http://host:8080");
        config.username = Some("alice".to_string());
        config.password = Some("s3cret".to_string());
        let proxy = ProxyManager::build_reqwest_proxy(&config);
        assert!(proxy.is_ok());
    }

    #[test]
    fn build_reqwest_proxy_rejects_malformed_url() {
        let config = socks5_proxy("not a url at all %%%");
        let result = ProxyManager::build_reqwest_proxy(&config);
        assert!(result.is_err());
    }

    #[test]
    fn build_client_succeeds_without_proxy() {
        let config = GlobalProxyConfig::default();
        let manager = ProxyManager::new(config);
        let client = manager.build_client("openai", Duration::from_secs(30));
        assert!(client.is_ok());
    }

    #[test]
    fn build_client_succeeds_with_valid_proxy() {
        let config = GlobalProxyConfig {
            url: Some("socks5://localhost:1080".to_string()),
            ..Default::default()
        };
        let manager = ProxyManager::new(config);
        let client = manager.build_client("openai", Duration::from_secs(30));
        assert!(client.is_ok());
    }

    #[test]
    fn build_client_falls_back_to_direct_when_fallback_enabled() {
        let config = GlobalProxyConfig {
            url: Some("not a valid url %%%".to_string()),
            fallback_direct: true,
            ..Default::default()
        };
        let manager = ProxyManager::new(config);
        let client = manager.build_client("openai", Duration::from_secs(30));
        assert!(
            client.is_ok(),
            "fallback_direct=true must produce a direct client when proxy build fails"
        );
    }

    #[test]
    fn build_client_errors_when_fallback_disabled_and_proxy_invalid() {
        let config = GlobalProxyConfig {
            url: Some("not a valid url %%%".to_string()),
            fallback_direct: false,
            ..Default::default()
        };
        let manager = ProxyManager::new(config);
        let result = manager.build_client("openai", Duration::from_secs(30));
        assert!(
            result.is_err(),
            "fallback_direct=false must propagate proxy build errors"
        );
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("fallback_direct"),
            "error message should mention fallback_direct, got: {}",
            err
        );
    }

    #[test]
    fn proxy_count_includes_all_sources() {
        let mut overrides = HashMap::new();
        overrides.insert("anthropic".to_string(), socks5_proxy("socks5://a:1080"));
        overrides.insert(
            "openai".to_string(),
            disabled_proxy("socks5://disabled:1080"),
        );
        let config = GlobalProxyConfig {
            url: Some("http://global:8080".to_string()),
            pool: vec![
                socks5_proxy("socks5://p1:1080"),
                disabled_proxy("socks5://p2-disabled:1080"),
                socks5_proxy("socks5://p3:1080"),
            ],
            rotate: true,
            overrides,
            fallback_direct: true,
        };
        let manager = ProxyManager::new(config);

        // 1 global + 2 enabled pool entries + 1 enabled override = 4
        assert_eq!(manager.proxy_count(), 4);
    }

    #[test]
    fn proxy_count_is_zero_for_default_config() {
        let manager = ProxyManager::new(GlobalProxyConfig::default());
        assert_eq!(manager.proxy_count(), 0);
        assert!(!manager.has_proxy());
    }

    #[test]
    fn has_proxy_returns_true_for_any_source() {
        let manager = ProxyManager::new(GlobalProxyConfig {
            url: Some("http://global:8080".to_string()),
            ..Default::default()
        });
        assert!(manager.has_proxy());
    }

    #[test]
    fn clone_preserves_config_and_resets_rotation() {
        let config = GlobalProxyConfig {
            pool: vec![
                socks5_proxy("socks5://p1:1080"),
                socks5_proxy("socks5://p2:1080"),
            ],
            rotate: true,
            ..Default::default()
        };
        let original = ProxyManager::new(config);
        let _ = original.select_proxy("openai");

        let cloned = original.clone();
        let first_after_clone = cloned.select_proxy("openai").unwrap();
        assert_eq!(
            first_after_clone.url, "socks5://p1:1080",
            "cloned manager must restart rotation from index 0"
        );
    }

    #[test]
    fn config_accessor_returns_reference() {
        let config = GlobalProxyConfig {
            url: Some("http://global:8080".to_string()),
            rotate: true,
            ..Default::default()
        };
        let manager = ProxyManager::new(config);
        assert!(manager.config().rotate);
        assert_eq!(
            manager.config().url.as_deref(),
            Some("http://global:8080")
        );
    }

    #[tokio::test]
    async fn health_check_returns_false_for_unreachable_proxy() {
        let manager = ProxyManager::new(GlobalProxyConfig::default());
        let mut config = socks5_proxy("socks5://127.0.0.1:1");
        config.health_timeout_secs = 1;
        let healthy = manager.health_check(&config).await.unwrap();
        assert!(!healthy, "proxy on a closed port must be reported unhealthy");
    }

    #[test]
    fn default_impl_uses_env_lookup() {
        let manager = ProxyManager::default();
        // Without any env vars set we expect an empty config; with env
        // vars set the manager would pick them up. Either way the call
        // must not panic.
        let _ = manager.has_proxy();
    }
}
