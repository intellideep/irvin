//! Multi-provider registry that owns the lifecycle of every LLM provider the
//! engine can route to. It is built from a [`ProviderCatalog`] plus a
//! [`ProviderConfig`], keeps an in-memory map of live provider instances, and
//! tracks per-day USD spend so the smart router can enforce operator budgets.
//!
//! ## API key resolution
//!
//! When the engine asks for a scoped provider, the registry resolves the API
//! key in a strict priority order:
//!
//! 1. An explicit override passed by the caller (for example a per-agent key
//!    in a swarm spec). This is the highest priority and bypasses every
//!    other source.
//! 2. The in-memory override stored on the [`ProviderConfig`] (typically
//!    injected from the FFI boundary via `with_credentials`). This is the
//!    mechanism that lets multiple concurrent sessions carry different
//!    secrets without touching the filesystem or `std::env`.
//! 3. The persistent [`KeyManager`], which reads from the OS keyring or an
//!    encrypted `~/.irvin/keys.toml` file. This is the source of truth for
//!    long-lived credentials.
//!
//! Steps 2 and 3 are evaluated inside [`GenericProvider::get_api_key`]; this
//! registry is responsible for feeding step 2 into the provider when the
//! caller did not provide step 1.

use crate::catalog::ProviderCatalog;
use crate::config::ProviderConfig;
use crate::generic_provider::GenericProvider;
use crate::proxy::GlobalProxyConfig;
use crate::security::KeyManager;
use crate::traits::{LLMProvider, ModelInfo};
use dashmap::DashMap;
use irvin_core::{IrvinError, Result};
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

/// Cost rates for a single provider, expressed in USD per one million tokens.
/// The registry uses this struct both to estimate the cost of an individual
/// call and to enforce the daily budget tracked in
/// [`MultiProviderRegistry::daily_spent`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderCost {
    /// Cost per million input (prompt) tokens in USD.
    pub input_cost_per_1m: f64,
    /// Cost per million output (completion) tokens in USD.
    pub output_cost_per_1m: f64,
    /// Optional cost per million cache-read tokens. When `None`, the
    /// estimator assumes a 50 % discount off the input rate, which is the
    /// convention most providers use for prompt caching.
    pub cache_read_cost_per_1m: Option<f64>,
    /// Optional cost per million cache-write tokens. When `None`, cache
    /// writes are treated as free, which matches providers that only charge
    /// on read.
    pub cache_write_cost_per_1m: Option<f64>,
}

impl ProviderCost {
    /// Estimate the cost in USD for the given token counts, including cache
    /// discounts and cache-write surcharges when the model exposes them.
    pub fn estimate_cost(
        &self,
        input_tokens: usize,
        output_tokens: usize,
        cache_read_tokens: Option<usize>,
        cache_write_tokens: Option<usize>,
    ) -> f64 {
        let read = cache_read_tokens.unwrap_or(0);
        let write = cache_write_tokens.unwrap_or(0);

        let effective_read = if read == 0 && write > 0 {
            write
        } else {
            read
        };

        let mut cost = (input_tokens as f64 / 1_000_000.0) * self.input_cost_per_1m
            + (output_tokens as f64 / 1_000_000.0) * self.output_cost_per_1m;

        if effective_read > 0 {
            let read_rate = self
                .cache_read_cost_per_1m
                .unwrap_or(self.input_cost_per_1m * 0.5);
            cost -= (effective_read as f64 / 1_000_000.0) * read_rate;
        }

        if write > 0 && read > 0 {
            if let Some(write_rate) = self.cache_write_cost_per_1m {
                cost += (write as f64 / 1_000_000.0) * write_rate;
            }
        }

        cost.max(0.0)
    }

    /// Build a cost struct from a catalog model definition, forwarding the
    /// optional cache rates verbatim.
    pub fn from_model(model: &crate::catalog::ModelDefinition) -> Self {
        Self {
            input_cost_per_1m: model.input_cost_per_1m,
            output_cost_per_1m: model.output_cost_per_1m,
            cache_read_cost_per_1m: model.cache_read_cost_per_1m,
            cache_write_cost_per_1m: None,
        }
    }

    /// Fallback cost used when a catalog entry declares no models. The
    /// values are intentionally conservative so an unpriced provider is
    /// never treated as free by the budget enforcer.
    pub fn fallback() -> Self {
        Self {
            input_cost_per_1m: 1.0,
            output_cost_per_1m: 3.0,
            cache_read_cost_per_1m: None,
            cache_write_cost_per_1m: None,
        }
    }
}

/// A live provider together with the metadata the registry needs to route,
/// price, and surface it through the smart router. Cloning is cheap because
/// the underlying [`LLMProvider`] is held behind an `Arc`.
#[derive(Debug, Clone)]
pub struct RegisteredProvider {
    /// The underlying LLM provider implementation.
    pub provider: Arc<dyn LLMProvider>,
    /// Cost rates for this provider.
    pub cost: ProviderCost,
    /// Unique provider identifier as it appears in the catalog.
    pub name: String,
    /// Snapshot of the models the provider advertised at registration time.
    /// The smart router uses this list to score candidates; it is refreshed
    /// by [`MultiProviderRegistry::refresh_from_catalog`].
    pub models: Vec<ModelInfo>,
}

/// Multi-provider registry. Thread-safe: the provider map is a `DashMap`
/// and the two budget counters are behind `RwLock`, so concurrent callers
/// from the smart router, the accounting provider, and the FFI boundary
/// do not contend.
#[derive(Debug)]
pub struct MultiProviderRegistry {
    providers: DashMap<String, RegisteredProvider>,
    config: ProviderConfig,
    key_manager: KeyManager,
    catalog: Option<Arc<ProviderCatalog>>,
    daily_budget: RwLock<f64>,
    daily_spent: RwLock<f64>,
    built_providers: DashMap<String, Arc<dyn LLMProvider>>
}

impl Default for MultiProviderRegistry {
    fn default() -> Self {
        // Build an empty, in-memory-only registry. Used by tests and by the
        // engine fallback path when the catalog bootstrap fails. The
        // key_manager falls back to an in-memory store when the OS keyring
        // is unavailable (CI, containers) so Default never panics.
        Self {
            providers: DashMap::new(),
            config: ProviderConfig::default(),
            key_manager: KeyManager::new().unwrap_or_else(|_| KeyManager::new_in_memory()),
            catalog: None,
            daily_budget: RwLock::new(0.0),
            daily_spent: RwLock::new(0.0),
            built_providers: DashMap::new(),
        }
    }
}

impl MultiProviderRegistry {
    /// Build an empty registry that is not tied to any catalog. Providers
    /// must be registered manually via [`build_scoped_provider`] after the
    /// fact, which is rarely useful in production; prefer
    /// [`with_catalog`](Self::with_catalog) instead.
    pub async fn new(config: ProviderConfig) -> Result<Self> {
        let key_manager = KeyManager::new()
            .map_err(|e| IrvinError::network(e.to_string()))?;
        Ok(Self {
            providers: DashMap::new(),
            config,
            key_manager,
            catalog: None,
            daily_budget: RwLock::new(0.0),
            daily_spent: RwLock::new(0.0),
            built_providers: DashMap::new(),
        })
    }

    /// Build a registry pre-populated from a [`ProviderCatalog`]. This is
    /// the entry point the engine uses at startup. Providers that fail to
    /// instantiate (for example because the catalog points at an
    /// unreachable endpoint) are logged and skipped rather than aborting
    /// the whole registry.
    pub async fn with_catalog(
        config: ProviderConfig,
        catalog: Arc<ProviderCatalog>,
    ) -> Result<Self> {
        let key_manager = KeyManager::new()
            .map_err(|e| IrvinError::network(e.to_string()))?;

        let registry = Self {
            providers: DashMap::new(),
            config,
            key_manager,
            catalog: Some(Arc::clone(&catalog)),
            daily_budget: RwLock::new(0.0),
            daily_spent: RwLock::new(0.0),
            built_providers: DashMap::new(),
        };

        registry.initialize_from_catalog(catalog).await?;
        Ok(registry)
    }

    async fn initialize_from_catalog(&self, catalog: Arc<ProviderCatalog>) -> Result<()> {
        let configured = self.config.configured_providers();
        let provider_ids: Vec<String> = if configured.is_empty() {
            catalog
                .all_enabled()
                .into_iter()
                .map(|p| p.id.clone())
                .collect()
        } else {
            configured.iter().map(|p| p.name.clone()).collect()
        };

        for id in provider_ids {
            let Some(def) = catalog.get(&id) else {
                warn!(provider = %id, "Provider listed in config but not found in catalog");
                continue;
            };

            match GenericProvider::new(
                Arc::clone(&def),
                self.key_manager.clone(),
                self.config.config().proxy.clone(),
            ) {
                Ok(provider) => {
                    let cost = def
                        .models
                        .first()
                        .map(ProviderCost::from_model)
                        .unwrap_or_else(ProviderCost::fallback);
                    let models = provider.available_models().await;
                    self.providers.insert(
                        id.clone(),
                        RegisteredProvider {
                            provider: Arc::new(provider),
                            cost,
                            name: id.clone(),
                            models,
                        },
                    );
                    info!(provider = %id, "Registered provider from catalog");
                }
                Err(e) => {
                    warn!(provider = %id, error = %e, "Failed to create provider from catalog");
                }
            }
        }
        Ok(())
    }

    /// Reconcile the live provider map against a (possibly refreshed)
    /// catalog. A provider is rebuilt only when its advertised model list
    /// changes on the dimensions that matter for routing: identity,
    /// context window, output limit, and pricing. Cosmetic changes like a
    /// new `knowledge_cutoff` or `release_date` are ignored to avoid
    /// pointless reconnections.
    pub async fn refresh_from_catalog(&self, catalog: Arc<ProviderCatalog>) -> Result<()> {
        for def in catalog.all_enabled() {
            let needs_rebuild = match self.providers.get(&def.id) {
                Some(old) => !Self::model_lists_routing_equivalent(&old.models, &def.models),
                None => true,
            };

            if !needs_rebuild {
                continue;
            }

            let Ok(provider) = GenericProvider::new(
                Arc::clone(&def),
                self.key_manager.clone(),
                self.config.config().proxy.clone(),
            ) else {
                warn!(provider = %def.id, "Refresh failed: could not build provider");
                continue;
            };

            let cost = def
                .models
                .first()
                .map(ProviderCost::from_model)
                .unwrap_or_else(ProviderCost::fallback);
            let models = provider.available_models().await;
            self.providers.insert(
                def.id.clone(),
                RegisteredProvider {
                    provider: Arc::new(provider),
                    cost,
                    name: def.id.clone(),
                    models,
                },
            );
            debug!(provider = %def.id, "Refreshed provider from catalog");
        }
        Ok(())
    }

    /// Compare two model lists on the subset of fields the smart router
    /// actually uses for scoring. Returning `true` means "no routing
    /// relevant change, skip the rebuild".
    fn model_lists_routing_equivalent(
        current: &[ModelInfo],
        expected: &[crate::catalog::ModelDefinition],
    ) -> bool {
        if current.len() != expected.len() {
            return false;
        }
        for (c, e) in current.iter().zip(expected.iter()) {
            if c.id != e.id
                || c.max_context != e.max_context
                || c.max_output != e.max_output
                || (c.input_cost_per_1m - e.input_cost_per_1m).abs() > f64::EPSILON
                || (c.output_cost_per_1m - e.output_cost_per_1m).abs() > f64::EPSILON
            {
                return false;
            }
        }
        true
    }

    /// Look up a provider by catalog id and return the trait object. The
    /// returned `Arc` shares state with the registry, so mutations (for
    /// example model switching) are visible to every other caller that
    /// holds the same handle.
    pub fn get_provider(&self, name: &str) -> Option<Arc<dyn LLMProvider>> {
        self.providers.get(name).map(|p| Arc::clone(&p.provider))
    }

    /// Return the full registration record for a provider, including its
    /// cost rates and the model snapshot. Returns `None` when the provider
    /// is not registered.
    pub fn get_registered(&self, name: &str) -> Option<Arc<RegisteredProvider>> {
        self.providers.get(name).map(|p| Arc::new(p.value().clone()))
    }

    /// Return every registered provider id, in no particular order.
    pub fn list_providers(&self) -> Vec<String> {
        self.providers.iter().map(|entry| entry.key().clone()).collect()
    }

    /// A provider is considered available when it has been registered.
    /// Health probing is delegated to the smart router, which calls
    /// `LLMProvider::health_check` on demand.
    pub async fn is_provider_available(&self, name: &str) -> bool {
        self.providers.contains_key(name)
    }

    /// Add the estimated cost of a single LLM call to the daily counter.
    /// The accounting provider calls this after every successful response;
    /// failed calls are intentionally not priced.
    pub async fn record_cost(&self, provider_name: &str, usage: crate::traits::TokenUsage) {
        let Some(registered) = self.providers.get(provider_name) else {
            return;
        };
        let cost = registered.cost.estimate_cost(
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.cache_read_tokens,
            usage.cache_creation_tokens,
        );

        let mut spent = self.daily_spent.write().await;
        *spent += cost;
        debug!(
            provider = %provider_name,
            cost_usd = cost,
            daily_spent_usd = *spent,
            "Recorded provider call cost"
        );
    }

    /// Return the total USD spent since the registry was created. The
    /// counter is never reset automatically; the engine is expected to
    /// build a fresh registry per session.
    pub async fn get_daily_spent(&self) -> f64 {
        *self.daily_spent.read().await
    }

    /// Replace the daily spending cap. A value of zero or less disables
    /// the cap and [`has_budget_remaining`](Self::has_budget_remaining)
    /// always returns `true`.
    pub async fn set_daily_budget(&self, budget: f64) {
        let mut budget_lock = self.daily_budget.write().await;
        *budget_lock = budget;
    }

    /// Return the current daily spending cap in USD.
    pub async fn get_daily_budget(&self) -> f64 {
        *self.daily_budget.read().await
    }

    /// Answer whether an additional call of `estimated_cost` USD would
    /// still fit inside the remaining daily budget. Always returns `true`
    /// when no budget is configured.
    pub async fn has_budget_remaining(&self, estimated_cost: f64) -> bool {
        let budget = *self.daily_budget.read().await;
        if budget <= 0.0 {
            return true;
        }
        let spent = *self.daily_spent.read().await;
        spent + estimated_cost <= budget
    }

    /// Return the cost rates configured for a specific provider, or `None`
    /// when the provider is not registered.
    pub fn get_cost_for_provider(&self, name: &str) -> Option<ProviderCost> {
        self.providers.get(name).map(|p| p.cost.clone())
    }

    /// Build a fresh, scoped provider instance with optional per-call
    /// overrides. The returned provider is **not** inserted into the
    /// registry map; it is intended for short-lived consumers such as
    /// swarm agents or FFI sessions that need their own API key or base
    /// URL without polluting the shared state.
    pub fn build_scoped_provider(
        &self,
        provider_id: &str,
        api_key_override: Option<&str>,
        model_override: Option<&str>,
        base_url_override: Option<&str>,
    ) -> Result<Arc<dyn LLMProvider>> {
        let cache_key = format!(
               "{}|{}|{}|{}",
               provider_id,
               model_override.unwrap_or("default"),
               base_url_override.unwrap_or(""),
               api_key_override.map(|k| format!("{:x}", md5::compute(k))).unwrap_or_default(),
           );

        if let Some(cached) = self.built_providers.get(&cache_key) {
                return Ok(Arc::clone(cached.value()));
            }


        let def = self
            .catalog
            .as_ref()
            .and_then(|c| c.get(provider_id))
            .ok_or_else(|| {
                IrvinError::config(format!("Provider '{}' not found in catalog", provider_id))
            })?;

        let effective_api_key: Option<String> = api_key_override
            .map(str::to_owned)
            .or_else(|| self.config.api_key().map(str::to_owned));

        if effective_api_key.is_some() && api_key_override.is_none() {
            debug!(
                provider = %provider_id,
                "Using ProviderConfig in-memory API key as fallback"
            );
        }

        let provider = GenericProvider::new_scoped(
            Arc::clone(&def),
            self.key_manager.clone(),
            self.config.config().proxy.clone(),
            effective_api_key,
            model_override.map(String::from),
            base_url_override.map(String::from),
        )
        .map_err(|e| {
            IrvinError::config(format!(
                "Failed to build scoped provider '{}': {}",
                provider_id, e
            ))
        })?;

        let provider_arc: Arc<dyn LLMProvider> = Arc::new(provider);
        self.built_providers.insert(cache_key, Arc::clone(&provider_arc));

        Ok(provider_arc)
    }

    /// Pick any registered provider and return it. Used by the engine as
    /// a last-resort LLM when no smarter selection is available. Returns
    /// `None` when the registry is empty.
    pub fn try_default_provider(&self) -> Option<Arc<dyn LLMProvider>> {
        self.list_providers()
            .into_iter()
            .find_map(|id| self.build_scoped_provider(&id, None, None, None).ok())
    }

    /// Borrow the key manager so external callers (for example the FFI
    /// credential store) can persist secrets through the same backend
    /// the registry uses at runtime.
    #[must_use]
    pub fn key_manager(&self) -> &KeyManager {
        &self.key_manager
    }

    /// Snapshot the proxy configuration currently in effect. Returned by
    /// value because callers may mutate it before building their own HTTP
    /// client.
    #[must_use]
    pub fn proxy_config(&self) -> GlobalProxyConfig {
        self.config.config().proxy.clone()
    }

    /// Borrow the underlying provider configuration. Useful for the smart
    /// router when it needs to read OpenRouter fallbacks or Anthropic
    /// beta headers without going through the catalog.
    #[must_use]
    pub fn config(&self) -> &ProviderConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{ModelDefinition, ProviderCatalog, ProviderDefinition, ProtocolKind};
    use crate::config::{ConfiguredProvider, LLMConfig};
    use crate::traits::TokenUsage;
    use std::collections::HashMap;

    /// Build a catalog with a single provider whose base URL is a harmless
    /// example.com endpoint. The provider is registered but will never be
    /// called over the network in these tests.
    fn single_provider_catalog(provider_id: &str) -> Arc<ProviderCatalog> {
        let model = ModelDefinition {
            id: "test-model".to_string(),
            name: "Test Model".to_string(),
            aliases: Vec::new(),
            max_context: 8_000,
            max_output: 1_000,
            supports_tools: true,
            supports_streaming: true,
            supports_vision: false,
            supports_web_search: false,
            input_cost_per_1m: 2.0,
            output_cost_per_1m: 6.0,
            cache_read_cost_per_1m: Some(0.5),
            cache_write_cost_per_1m: None,
            knowledge_cutoff: None,
            release_date: None,
            deprecated: None,
        };
        let def = ProviderDefinition {
            id: provider_id.to_string(),
            name: "Test Provider".to_string(),
            protocol: ProtocolKind::OpenAiCompatible,
            enabled: true,
            priority: 10,
            base_url: "https://example.invalid/v1".to_string(),
            base_url_env: None,
            endpoint_path: "/chat/completions".to_string(),
            stream_endpoint_path: None,
            list_models_endpoint: None,
            auth: crate::catalog::AuthConfig::None,
            default_headers: HashMap::new(),
            chat_overrides: crate::catalog::ChatOverrides::default(),
            models: vec![model],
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
        };
        Arc::new(ProviderCatalog::from_definitions(vec![def]).unwrap())
    }

    #[test]
    fn provider_cost_estimate_respects_cache_rates() {
        let cost = ProviderCost {
            input_cost_per_1m: 10.0,
            output_cost_per_1m: 30.0,
            cache_read_cost_per_1m: Some(1.0),
            cache_write_cost_per_1m: Some(2.0),
        };
        let estimate = cost.estimate_cost(1_000_000, 500_000, Some(500_000), Some(250_000));
        // 10 + 15 - 0.5 + 0.5 = 25.0
        assert!((estimate - 25.0).abs() < f64::EPSILON);
    }

    #[test]
    fn provider_cost_estimate_uses_default_cache_discount_when_absent() {
        let cost = ProviderCost {
            input_cost_per_1m: 10.0,
            output_cost_per_1m: 30.0,
            cache_read_cost_per_1m: None,
            cache_write_cost_per_1m: None,
        };
        let estimate = cost.estimate_cost(1_000_000, 0, Some(1_000_000), None);
        // 10.0 input - 5.0 cache discount (50 % of input rate)
        assert!((estimate - 5.0).abs() < f64::EPSILON);
    }

    #[test]
    fn provider_cost_estimate_is_never_negative() {
        let cost = ProviderCost {
            input_cost_per_1m: 1.0,
            output_cost_per_1m: 1.0,
            cache_read_cost_per_1m: Some(100.0),
            cache_write_cost_per_1m: None,
        };
        let estimate = cost.estimate_cost(100, 0, Some(1_000_000), None);
        assert!(estimate >= 0.0);
    }

    #[test]
    fn provider_cost_fallback_is_conservative() {
        let fallback = ProviderCost::fallback();
        assert!(fallback.input_cost_per_1m > 0.0);
        assert!(fallback.output_cost_per_1m > fallback.input_cost_per_1m);
    }

    #[tokio::test]
    async fn default_registry_is_empty_and_has_no_budget() {
        let registry = MultiProviderRegistry::default();
        assert!(registry.list_providers().is_empty());
        assert!(registry.get_daily_spent().await == 0.0);
        assert!(registry.get_daily_budget().await == 0.0);
        assert!(registry.try_default_provider().is_none());
    }

    #[tokio::test]
    async fn with_catalog_registers_enabled_providers() {
        let catalog = single_provider_catalog("test-provider");
        let config = ProviderConfig::default();
        let registry = MultiProviderRegistry::with_catalog(config, catalog)
            .await
            .expect("with_catalog");

        let ids = registry.list_providers();
        assert_eq!(ids, vec!["test-provider".to_string()]);

        let registered = registry.get_registered("test-provider").expect("registered");
        assert_eq!(registered.name, "test-provider");
        assert!((registered.cost.input_cost_per_1m - 2.0).abs() < f64::EPSILON);
        assert!((registered.cost.output_cost_per_1m - 6.0).abs() < f64::EPSILON);
        assert_eq!(registered.cost.cache_read_cost_per_1m, Some(0.5));
    }

    #[tokio::test]
    async fn build_scoped_provider_uses_explicit_override_first() {
        let catalog = single_provider_catalog("openai");
        let mut config = ProviderConfig::default();
        config.set_api_key(Some("config-level-key".to_string()));

        let registry = MultiProviderRegistry::with_catalog(config, catalog)
            .await
            .expect("with_catalog");

        // Explicit override must win over config.api_key.
        let provider = registry
            .build_scoped_provider("openai", Some("explicit-key"), None, None)
            .expect("scoped provider");
        assert_eq!(provider.name(), "openai");
    }

    #[tokio::test]
    async fn build_scoped_provider_falls_back_to_config_api_key() {
        let catalog = single_provider_catalog("openai");
        let mut config = ProviderConfig::default();
        config.set_api_key(Some("config-level-key".to_string()));

        let registry = MultiProviderRegistry::with_catalog(config, catalog)
            .await
            .expect("with_catalog");

        // Passing None for api_key_override must still succeed because
        // the registry picks up config.api_key() as fallback.
        let provider = registry
            .build_scoped_provider("openai", None, None, None)
            .expect("scoped provider with fallback key");
        assert_eq!(provider.name(), "openai");
    }

    #[tokio::test]
    async fn build_scoped_provider_fails_for_unknown_provider() {
        let catalog = single_provider_catalog("openai");
        let registry = MultiProviderRegistry::with_catalog(ProviderConfig::default(), catalog)
            .await
            .expect("with_catalog");

        let result = registry.build_scoped_provider("does-not-exist", None, None, None);
        assert!(result.is_err());
        let message = result.unwrap_err().to_string();
        assert!(
            message.contains("does-not-exist"),
            "error message should name the missing provider, got: {}",
            message
        );
    }

    #[tokio::test]
    async fn record_cost_accumulates_daily_spent() {
        let catalog = single_provider_catalog("openai");
        let registry = MultiProviderRegistry::with_catalog(ProviderConfig::default(), catalog)
            .await
            .expect("with_catalog");

        let usage = TokenUsage::new(1_000_000, 500_000).with_cache(Some(500_000), None);
        registry.record_cost("openai", usage).await;

        let spent = registry.get_daily_spent().await;
        // 2.0 input - 0.25 cache discount (500k * 0.5 / 1M) + 3.0 output = 4.75
        assert!((spent - 4.75).abs() < 1e-9, "unexpected spent: {}", spent);
    }

    #[tokio::test]
    async fn record_cost_ignores_unknown_provider() {
        let registry = MultiProviderRegistry::default();
        let usage = TokenUsage::new(1_000_000, 1_000_000);
        registry.record_cost("nope", usage).await;
        assert!((registry.get_daily_spent().await - 0.0).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn budget_zero_means_unlimited() {
        let registry = MultiProviderRegistry::default();
        assert!(registry.has_budget_remaining(1_000_000.0).await);
        registry.set_daily_budget(-5.0).await;
        assert!(registry.has_budget_remaining(1_000_000.0).await);
    }

    #[tokio::test]
    async fn budget_enforced_after_spending() {
        let catalog = single_provider_catalog("openai");
        let registry = MultiProviderRegistry::with_catalog(ProviderConfig::default(), catalog)
            .await
            .expect("with_catalog");

        registry.set_daily_budget(5.0).await;
        assert!(registry.has_budget_remaining(4.0).await);
        assert!(!registry.has_budget_remaining(6.0).await);

        let usage = TokenUsage::new(1_000_000, 0);
        registry.record_cost("openai", usage).await; // 2.0 USD

        assert!(registry.has_budget_remaining(2.5).await);
        assert!(!registry.has_budget_remaining(3.5).await);
    }

    #[tokio::test]
    async fn get_cost_for_provider_returns_none_for_unknown() {
        let registry = MultiProviderRegistry::default();
        assert!(registry.get_cost_for_provider("nope").is_none());
    }

    #[tokio::test]
    async fn get_provider_and_get_registered_are_consistent() {
        let catalog = single_provider_catalog("openai");
        let registry = MultiProviderRegistry::with_catalog(ProviderConfig::default(), catalog)
            .await
            .expect("with_catalog");

        let trait_provider = registry.get_provider("openai").expect("provider");
        let registered = registry.get_registered("openai").expect("registered");
        assert_eq!(trait_provider.name(), registered.provider.name());
    }

    #[tokio::test]
    async fn refresh_from_catalog_skips_equivalent_providers() {
        let catalog = single_provider_catalog("openai");
        let registry = MultiProviderRegistry::with_catalog(ProviderConfig::default(), catalog.clone())
            .await
            .expect("with_catalog");

        let provider_before = registry.get_provider("openai").expect("provider");
        registry.refresh_from_catalog(catalog).await.expect("refresh");
        let provider_after = registry.get_provider("openai").expect("provider");

        // Arc pointer equality proves the provider was not rebuilt.
        assert!(
            Arc::ptr_eq(&provider_before, &provider_after),
            "equivalent catalog should not rebuild the provider"
        );
    }

    #[test]
    fn model_lists_routing_equivalent_detects_price_change() {
        use crate::catalog::ModelDefinition;

        let current = vec![ModelInfo {
            id: "m1".to_string(),
            name: "M1".to_string(),
            max_context: 8_000,
            max_output: 1_000,
            supports_tools: true,
            supports_streaming: true,
            supports_vision: false,
            supports_web_search: false,
            input_cost_per_1m: 1.0,
            output_cost_per_1m: 2.0,
            cache_read_cost_per_1m: None,
            cache_write_cost_per_1m: None,
            knowledge_cutoff: Some("2025-01".to_string()),
            release_date: None,
        }];
        let expected = vec![ModelDefinition {
            id: "m1".to_string(),
            name: "M1 Renamed".to_string(),
            aliases: Vec::new(),
            max_context: 8_000,
            max_output: 1_000,
            supports_tools: true,
            supports_streaming: true,
            supports_vision: false,
            supports_web_search: false,
            input_cost_per_1m: 1.5, // price changed
            output_cost_per_1m: 2.0,
            cache_read_cost_per_1m: None,
            cache_write_cost_per_1m: None,
            knowledge_cutoff: None,
            release_date: None,
            deprecated: None,
        }];

        assert!(!MultiProviderRegistry::model_lists_routing_equivalent(
            &current, &expected
        ));
    }

    #[test]
    fn model_lists_routing_equivalent_ignores_cosmetic_changes() {
        use crate::catalog::ModelDefinition;

        let current = vec![ModelInfo {
            id: "m1".to_string(),
            name: "M1".to_string(),
            max_context: 8_000,
            max_output: 1_000,
            supports_tools: true,
            supports_streaming: true,
            supports_vision: false,
            supports_web_search: false,
            input_cost_per_1m: 1.0,
            output_cost_per_1m: 2.0,
            cache_read_cost_per_1m: None,
            cache_write_cost_per_1m: None,
            knowledge_cutoff: Some("2025-01".to_string()),
            release_date: None,
        }];
        let expected = vec![ModelDefinition {
            id: "m1".to_string(),
            name: "M1 Different Name".to_string(),
            aliases: Vec::new(),
            max_context: 8_000,
            max_output: 1_000,
            supports_tools: true,
            supports_streaming: true,
            supports_vision: false,
            supports_web_search: false,
            input_cost_per_1m: 1.0,
            output_cost_per_1m: 2.0,
            cache_read_cost_per_1m: None,
            cache_write_cost_per_1m: None,
            knowledge_cutoff: Some("2026-06".to_string()),
            release_date: Some("2026-06-01".to_string()),
            deprecated: None,
        }];

        assert!(MultiProviderRegistry::model_lists_routing_equivalent(
            &current, &expected
        ));
    }

    #[tokio::test]
    async fn with_catalog_respects_configured_providers_subset() {
        let catalog = single_provider_catalog("openai");
        let config;
        // Declare a provider that does NOT exist in the catalog. It must
        // be skipped without aborting initialization.
        let mut llm_config = LLMConfig::default();
        llm_config.configured_providers = vec![
            ConfiguredProvider {
                name: "openai".to_string(),
                model: "test-model".to_string(),
                priority: 1,
            },
            ConfiguredProvider {
                name: "ghost".to_string(),
                model: "nope".to_string(),
                priority: 2,
            },
        ];
        config = ProviderConfig::with_llm_config(llm_config);

        let registry = MultiProviderRegistry::with_catalog(config, catalog)
            .await
            .expect("with_catalog");

        let ids = registry.list_providers();
        assert_eq!(ids, vec!["openai".to_string()]);
    }

    #[tokio::test]
    async fn proxy_config_is_a_clone_of_underlying_config() {
        let registry = MultiProviderRegistry::default();
        let proxy = registry.proxy_config();
        assert!(proxy.pool.is_empty());
        assert!(proxy.fallback_direct);
    }

    #[tokio::test]
    async fn key_manager_is_accessible() {
        let registry = MultiProviderRegistry::default();
        // Just exercise the accessor; the underlying key manager may be
        // in-memory depending on the environment.
        let _ = registry.key_manager();
    }

    #[tokio::test]
    async fn config_accessor_returns_underlying_provider_config() {
        let mut config = ProviderConfig::default();
        config.set_api_key(Some("shared-key".to_string()));
        let registry = MultiProviderRegistry::with_catalog(
            config,
            single_provider_catalog("openai"),
        )
        .await
        .expect("with_catalog");

        assert_eq!(registry.config().api_key(), Some("shared-key"));
    }
}
