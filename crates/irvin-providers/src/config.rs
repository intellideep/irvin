//! Configuration layer for the LLM provider subsystem.
//!
//! This module defines the serializable shape of the provider configuration
//! (what the engine reads from `.irvin.json` or the FFI boundary) and the
//! runtime facade `ProviderConfig` that the rest of the crate consumes.
//! The split exists because the on-disk format is stable and versioned,
//! while the runtime object adds derived accessors and may carry transient
//! state such as an explicit base URL or an API key override that must
//! never touch `std::env` or the filesystem to remain thread-safe.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Top-level LLM configuration as it appears on disk or across the FFI
/// boundary. It captures everything the engine needs to pick a provider,
/// build a request, and fall back when the primary call fails. The struct
/// is versioned through `serde` defaults so older configuration files
/// continue to load even after new fields are added.
///
/// Note that this struct deliberately does NOT carry an API key: secrets
/// belong to `KeyManager`, not to the serializable configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LLMConfig {
    /// Identifier of the provider the engine should use when the caller
    /// does not specify one. Must match a key in `provider_models` or in
    /// `configured_providers` for the routing layer to resolve it.
    pub active_provider: String,
    /// Per-provider model overrides. The key is the provider name
    /// (lower-cased) and the value is the model identifier the adapter
    /// will forward verbatim to the upstream API.
    #[serde(default)]
    pub provider_models: HashMap<String, String>,
    /// Default chat options applied when the caller does not pass an
    /// explicit `ChatOptions` value. Fields left at their type defaults
    /// are forwarded to the adapter, which decides the provider-side
    /// fallback.
    pub default_options: ChatOptionsConfig,
    /// Whether streaming responses are enabled when the caller does not
    /// opt in or out explicitly. Most adapters treat this as a hint and
    /// still honour per-request overrides.
    pub default_streaming: bool,
    /// HTTP request timeout in seconds, applied to both the connection
    /// and the body read phases. The retry layer treats timeouts as
    /// retryable errors.
    pub timeout_seconds: u64,
    /// Maximum number of retries on transient failures before the call
    /// is reported as a hard error. Retries use exponential back-off
    /// with jitter, configured in `RetryConfig`.
    pub max_retries: u32,
    /// Global proxy configuration applied to every outbound request
    /// unless a provider declares its own override.
    #[serde(default)]
    pub proxy: crate::proxy::GlobalProxyConfig,
    /// Providers that the operator has explicitly configured, together
    /// with their routing priority. The smart router walks this list in
    /// ascending priority order when scoring candidates.
    #[serde(default)]
    pub configured_providers: Vec<ConfiguredProvider>,
    /// Model identifiers the OpenRouter adapter should try when the
    /// primary model is unavailable or rate-limited. Ordered from most
    /// to least preferred. Defaults to the current Chinese flagship
    /// models available on OpenRouter.
    #[serde(default)]
    pub openrouter_fallbacks: Vec<String>,
    /// Beta feature flags sent as `anthropic-beta` headers on every
    /// Anthropic request. Each entry must match a flag accepted by the
    /// Anthropic API at call time; unknown flags are silently ignored
    /// by the upstream service.
    #[serde(default)]
    pub anthropic_beta_features: Vec<String>,
}

/// A single entry in `LLMConfig::configured_providers`. The combination
/// of `name` and `model` tells the registry which upstream to call and
/// which model identifier to advertise; `priority` drives the order in
/// which the smart router considers the provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfiguredProvider {
    /// Provider name as it appears in the catalog (for example `openai`,
    /// `anthropic`, `deepseek`, `qwen`). Case-insensitive at lookup
    /// time but preserved as entered for display purposes.
    pub name: String,
    /// Model identifier forwarded to the provider adapter. Must be a
    /// model the upstream currently accepts; the registry does not
    /// validate it against the catalog to allow passthrough of newly
    /// released models before the catalog is updated.
    pub model: String,
    /// Routing priority. Lower values are tried first. The default of
    /// 100 places unconfigured providers below explicitly ordered ones
    /// without forcing the operator to pick a specific slot.
    #[serde(default = "default_provider_priority")]
    pub priority: u32,
}

fn default_provider_priority() -> u32 {
    100
}

impl Default for LLMConfig {
    fn default() -> Self {
        Self {
            active_provider: "openai".to_string(),
            provider_models: HashMap::new(),
            default_options: ChatOptionsConfig::default(),
            default_streaming: true,
            timeout_seconds: 120,
            max_retries: 3,
            proxy: crate::proxy::GlobalProxyConfig::default(),
            configured_providers: Vec::new(),
            openrouter_fallbacks: vec![
                "deepseek/deepseek-v3.1".to_string(),
                "deepseek/deepseek-r1-0528".to_string(),
                "qwen/qwen3-235b-a22b:free".to_string(),
                "qwen/qwen3-coder".to_string(),
            ],
            anthropic_beta_features: vec![
                "interleaved-thinking-2025-05-14".to_string(),
            ],
        }
    }
}

impl LLMConfig {
    /// Alias of `Default::default()` provided so call sites that read
    /// from environment-shaped sources can stay symmetric with
    /// `ProviderConfig::from_env`. No environment variables are
    /// inspected here; the engine layer is responsible for merging env
    /// overrides on top of the returned value.
    pub fn from_env() -> Self {
        Self::default()
    }
}

/// Subset of chat options that can be serialized into a configuration
/// file. Values left at their type defaults are forwarded to the
/// adapter, which applies provider-specific fallbacks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatOptionsConfig {
    /// Sampling temperature. Values near zero make the model
    /// deterministic; values above one increase randomness.
    pub temperature: f32,
    /// Nucleus sampling threshold. The adapter keeps the smallest set
    /// of tokens whose cumulative probability exceeds this value.
    pub top_p: f32,
    /// Hard cap on output tokens. When `None`, the adapter defers to
    /// the provider's model-specific default.
    pub max_tokens: Option<usize>,
    /// Frequency penalty applied to tokens that already appear in the
    /// completion, reducing repetition.
    pub frequency_penalty: f32,
    /// Presence penalty applied to tokens that appear anywhere in the
    /// context, encouraging the model to introduce new topics.
    pub presence_penalty: f32,
}

impl Default for ChatOptionsConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 1.0,
            max_tokens: None,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        }
    }
}

impl ChatOptionsConfig {
    /// Project the serializable configuration into the runtime
    /// `ChatOptions` struct consumed by adapters. Unset fields are
    /// filled from `ChatOptions::default()`, so callers can rely on
    /// adapter-side fallbacks for stop sequences, tools, and response
    /// format.
    pub fn to_chat_options(&self) -> super::traits::ChatOptions {
        super::traits::ChatOptions {
            temperature: self.temperature,
            top_p: self.top_p,
            max_tokens: self.max_tokens,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            ..Default::default()
        }
    }
}

/// On-disk shape of an Irvin configuration file. Today the file only
/// carries the `llm` section, but the wrapper exists so future
/// additions (telemetry, guardian rules, subsystem overrides) can land
/// without breaking the outer schema.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct IrvinConfigFile {
    /// LLM provider configuration. Missing sections fall back to
    /// `LLMConfig::default()` thanks to `#[serde(default)]`.
    #[serde(default)]
    pub llm: LLMConfig,
}

/// Runtime view of the provider configuration. Wraps an `LLMConfig`
/// with derived accessors and transient state that must not be
/// serialized, such as an explicit base URL or API key override
/// injected from the FFI layer. The struct deliberately avoids
/// `std::env::set_var` and never writes secrets to disk so it remains
/// safe to construct concurrently from multiple threads.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProviderConfig {
    config: LLMConfig,
    /// Optional explicit base URL for local or custom providers. Set by
    /// the FFI boundary when the operator passes `--base-url`; never
    /// read from the environment to keep the object thread-safe.
    pub base_url: Option<String>,
    /// Optional in-memory API key override. Used by FFI callers that
    /// already hold a secret (for example `AgentRuntimeInput::api_key`
    /// after `SecretRef::resolve`). Never persisted, never written to
    /// `KeyManager` by this module. When `None`, the registry falls
    /// back to `KeyManager` resolution per the provider's `AuthConfig`.
    pub api_key: Option<String>,
}

impl ProviderConfig {
    /// Build a runtime configuration seeded with the same values as
    /// `LLMConfig::default()`. Callers that need environment overrides
    /// should layer them on top of the returned value.
    pub fn from_env() -> Self {
        Self {
            config: LLMConfig::default(),
            base_url: None,
            api_key: None,
        }
    }

    /// Build a runtime configuration from explicit credentials, bypassing
    /// the environment entirely. This entry point exists for the FFI
    /// layer, where multiple sessions may construct providers
    /// concurrently and mutating `std::env` would race.
    ///
    /// The `api_key` is kept in memory only: it is NOT stored in
    /// `KeyManager` by this call. Callers that need the key to survive
    /// process restarts must persist it through `KeyManager` or
    /// `SecretsManager` separately. See
    /// `irvin-engine::resolve::llm::resolve_llm_provider` for the
    /// authoritative resolution flow.
    pub fn with_credentials(
        api_key: Option<String>,
        model: Option<String>,
        base_url: Option<String>,
    ) -> Self {
        let mut config = Self::from_env();
        if let Some(model) = model {
            config
                .config
                .provider_models
                .insert(config.config.active_provider.clone(), model);
        }
        config.base_url = base_url;
        config.api_key = api_key;
        config
    }

    /// Name of the provider the engine should use by default.
    pub fn active_provider(&self) -> &str {
        &self.config.active_provider
    }

    /// Replace the active provider. The name is lower-cased to match
    /// the convention used by the catalog and the registry lookups.
    pub fn set_active_provider(&mut self, provider: &str) -> Result<()> {
        self.config.active_provider = provider.to_lowercase();
        Ok(())
    }

    /// Return the model identifier configured for `provider`, if any.
    /// The lookup is case-insensitive to tolerate values read from
    /// heterogeneous sources.
    pub fn get_model(&self, provider: &str) -> Option<&str> {
        self.config
            .provider_models
            .get(&provider.to_lowercase())
            .map(String::as_str)
    }

    /// Associate `model` with `provider`, replacing any previous value.
    pub fn set_model(&mut self, provider: &str, model: &str) -> Result<()> {
        self.config
            .provider_models
            .insert(provider.to_lowercase(), model.to_string());
        Ok(())
    }

    /// Return the in-memory API key override, if any. The registry uses
    /// this value as the highest-priority source before consulting
    /// `KeyManager` and environment variables.
    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// Replace the in-memory API key override. Pass `None` to clear it
    /// and force the registry to fall back to `KeyManager` resolution.
    pub fn set_api_key(&mut self, api_key: Option<String>) {
        self.api_key = api_key;
    }

    /// Return the default chat options derived from the configuration.
    pub fn default_options(&self) -> super::traits::ChatOptions {
        self.config.default_options.to_chat_options()
    }

    /// Return the HTTP request timeout as a `Duration`.
    pub fn timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.config.timeout_seconds)
    }

    /// Return the maximum number of retries on transient failures.
    pub fn max_retries(&self) -> u32 {
        self.config.max_retries
    }

    /// Return whether streaming is enabled when the caller does not
    /// specify otherwise.
    pub fn default_streaming(&self) -> bool {
        self.config.default_streaming
    }

    /// Borrow the underlying serializable configuration.
    pub fn config(&self) -> &LLMConfig {
        &self.config
    }

    /// Return every explicitly configured provider, sorted by ascending
    /// priority so the smart router can iterate the slice directly.
    pub fn configured_providers(&self) -> Vec<&ConfiguredProvider> {
        let mut providers: Vec<_> = self.config.configured_providers.iter().collect();
        providers.sort_by_key(|p| p.priority);
        providers
    }

    /// The smart router engages only when the operator has declared at
    /// least two providers; with a single provider there is nothing to
    /// route between and the extra latency is not justified.
    pub fn should_use_smart_router(&self) -> bool {
        self.config.configured_providers.len() >= 2
    }

    /// Insert or update a provider entry. When a provider with the same
    /// `name` already exists its model and priority are overwritten;
    /// otherwise a new entry is appended. The `provider_models` map is
    /// kept in sync so lookups through `get_model` see the change.
    pub fn add_provider(&mut self, name: &str, model: &str, priority: u32) -> Result<()> {
        if let Some(existing) = self
            .config
            .configured_providers
            .iter_mut()
            .find(|p| p.name == name)
        {
            existing.model = model.to_string();
            existing.priority = priority;
        } else {
            self.config.configured_providers.push(ConfiguredProvider {
                name: name.to_string(),
                model: model.to_string(),
                priority,
            });
        }
        self.config
            .provider_models
            .insert(name.to_string(), model.to_string());
        Ok(())
    }

    /// Remove a provider by name. The entry is dropped from both the
    /// explicit list and the `provider_models` map. No error is raised
    /// when the provider was not present.
    pub fn remove_provider(&mut self, name: &str) -> Result<()> {
        self.config.configured_providers.retain(|p| p.name != name);
        self.config.provider_models.remove(name);
        Ok(())
    }

    /// Borrow the OpenRouter fallback model list.
    pub fn get_openrouter_fallbacks(&self) -> &[String] {
        &self.config.openrouter_fallbacks
    }

    /// Replace the OpenRouter fallback list wholesale.
    pub fn set_openrouter_fallbacks(&mut self, fallbacks: Vec<String>) -> Result<()> {
        self.config.openrouter_fallbacks = fallbacks;
        Ok(())
    }

    /// Clone the Anthropic beta feature flags. Returned by value because
    /// adapters mutate the header list per request.
    pub fn get_anthropic_beta_headers(&self) -> Vec<String> {
        self.config.anthropic_beta_features.clone()
    }

    /// Replace the Anthropic beta feature flags wholesale.
    pub fn set_anthropic_beta_features(&mut self, features: Vec<String>) -> Result<()> {
        self.config.anthropic_beta_features = features;
        Ok(())
    }

    /// Build a runtime configuration from an explicit LLMConfig.
    pub fn with_llm_config(config: LLMConfig) -> Self {
        Self {
            config,
            base_url: None,
            api_key: None,
        }
    }
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_carries_openai_and_chinese_fallbacks() {
        let config = LLMConfig::default();
        assert_eq!(config.active_provider, "openai");
        assert!(config.provider_models.is_empty());
        assert!(config.configured_providers.is_empty());
        assert!(config.default_streaming);
        assert_eq!(config.timeout_seconds, 120);
        assert_eq!(config.max_retries, 3);
        assert_eq!(
            config.openrouter_fallbacks,
            vec![
                "deepseek/deepseek-v3.1",
                "deepseek/deepseek-r1-0528",
                "qwen/qwen3-235b-a22b:free",
                "qwen/qwen3-coder",
            ]
        );
        assert!(config
            .openrouter_fallbacks
            .iter()
            .all(|m| m.starts_with("deepseek/") || m.starts_with("qwen/")));
    }

    #[test]
    fn from_env_is_identical_to_default() {
        let a = LLMConfig::default();
        let b = LLMConfig::from_env();
        assert_eq!(a.active_provider, b.active_provider);
        assert_eq!(a.timeout_seconds, b.timeout_seconds);
        assert_eq!(a.openrouter_fallbacks, b.openrouter_fallbacks);
    }

    #[test]
    fn chat_options_config_propagates_all_fields() {
        let cfg = ChatOptionsConfig {
            temperature: 0.5,
            top_p: 0.9,
            max_tokens: Some(1000),
            frequency_penalty: 0.1,
            presence_penalty: 0.2,
        };
        let opts = cfg.to_chat_options();
        assert!((opts.temperature - 0.5).abs() < f32::EPSILON);
        assert!((opts.top_p - 0.9).abs() < f32::EPSILON);
        assert_eq!(opts.max_tokens, Some(1000));
        assert!((opts.frequency_penalty - 0.1).abs() < f32::EPSILON);
        assert!((opts.presence_penalty - 0.2).abs() < f32::EPSILON);
        assert!(opts.stop.is_empty());
        assert!(opts.tools.is_empty());
    }

    #[test]
    fn chat_options_config_default_uses_neutral_sampling() {
        let cfg = ChatOptionsConfig::default();
        let opts = cfg.to_chat_options();
        assert!((opts.temperature - 0.7).abs() < f32::EPSILON);
        assert!((opts.top_p - 1.0).abs() < f32::EPSILON);
        assert_eq!(opts.max_tokens, None);
        assert_eq!(opts.frequency_penalty, 0.0);
        assert_eq!(opts.presence_penalty, 0.0);
    }

    #[test]
    fn provider_config_active_provider_lowercases_on_set() {
        let mut cfg = ProviderConfig::default();
        cfg.set_active_provider("DeepSeek").unwrap();
        assert_eq!(cfg.active_provider(), "deepseek");
        cfg.set_active_provider("QWEN").unwrap();
        assert_eq!(cfg.active_provider(), "qwen");
    }

    #[test]
    fn provider_config_model_lookup_is_case_insensitive() {
        let mut cfg = ProviderConfig::default();
        cfg.set_model("OpenAI", "gpt-4o").unwrap();
        assert_eq!(cfg.get_model("openai"), Some("gpt-4o"));
        assert_eq!(cfg.get_model("OPENAI"), Some("gpt-4o"));
        assert_eq!(cfg.get_model("missing"), None);
    }

    #[test]
    fn provider_config_set_model_replaces_existing_entry() {
        let mut cfg = ProviderConfig::default();
        cfg.set_model("anthropic", "claude-3-opus").unwrap();
        cfg.set_model("anthropic", "claude-3.5-sonnet").unwrap();
        assert_eq!(cfg.get_model("anthropic"), Some("claude-3.5-sonnet"));
    }

    #[test]
    fn provider_config_add_provider_inserts_and_updates() {
        let mut cfg = ProviderConfig::default();
        cfg.add_provider("deepseek", "deepseek-v3.1", 10).unwrap();
        cfg.add_provider("qwen", "qwen3-coder", 20).unwrap();

        assert_eq!(cfg.configured_providers().len(), 2);
        assert_eq!(cfg.get_model("deepseek"), Some("deepseek-v3.1"));
        assert_eq!(cfg.get_model("qwen"), Some("qwen3-coder"));

        cfg.add_provider("deepseek", "deepseek-r1-0528", 5).unwrap();
        assert_eq!(cfg.configured_providers().len(), 2);
        assert_eq!(cfg.get_model("deepseek"), Some("deepseek-r1-0528"));
    }

    #[test]
    fn provider_config_configured_providers_are_sorted_by_priority() {
        let mut cfg = ProviderConfig::default();
        cfg.add_provider("qwen", "qwen3-235b-a22b", 50).unwrap();
        cfg.add_provider("deepseek", "deepseek-v3.1", 10).unwrap();
        cfg.add_provider("openai", "gpt-4o", 30).unwrap();

        let names: Vec<&str> = cfg
            .configured_providers()
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(names, vec!["deepseek", "openai", "qwen"]);
    }

    #[test]
    fn provider_config_remove_provider_clears_both_maps() {
        let mut cfg = ProviderConfig::default();
        cfg.add_provider("deepseek", "deepseek-v3.1", 10).unwrap();
        cfg.add_provider("qwen", "qwen3-coder", 20).unwrap();

        cfg.remove_provider("deepseek").unwrap();
        assert_eq!(cfg.configured_providers().len(), 1);
        assert_eq!(cfg.get_model("deepseek"), None);
        assert_eq!(cfg.get_model("qwen"), Some("qwen3-coder"));

        cfg.remove_provider("nonexistent").unwrap();
        assert_eq!(cfg.configured_providers().len(), 1);
    }

    #[test]
    fn provider_config_should_use_smart_router_requires_two_providers() {
        let mut cfg = ProviderConfig::default();
        assert!(!cfg.should_use_smart_router());

        cfg.add_provider("deepseek", "deepseek-v3.1", 10).unwrap();
        assert!(!cfg.should_use_smart_router());

        cfg.add_provider("qwen", "qwen3-coder", 20).unwrap();
        assert!(cfg.should_use_smart_router());
    }

    #[test]
    fn provider_config_timeout_respects_seconds_field() {
        let mut cfg = ProviderConfig::default();
        assert_eq!(cfg.timeout(), std::time::Duration::from_secs(120));
        cfg.config.timeout_seconds = 30;
        assert_eq!(cfg.timeout(), std::time::Duration::from_secs(30));
    }

    #[test]
    fn provider_config_max_retries_and_streaming_match_llm_config() {
        let mut cfg = ProviderConfig::default();
        assert_eq!(cfg.max_retries(), 3);
        assert!(cfg.default_streaming());
        cfg.config.max_retries = 7;
        cfg.config.default_streaming = false;
        assert_eq!(cfg.max_retries(), 7);
        assert!(!cfg.default_streaming());
    }

    #[test]
    fn provider_config_openrouter_fallbacks_round_trip() {
        let mut cfg = ProviderConfig::default();
        let custom = vec![
            "deepseek/deepseek-chat".to_string(),
            "qwen/qwen-2.5-72b-instruct".to_string(),
        ];
        cfg.set_openrouter_fallbacks(custom.clone()).unwrap();
        assert_eq!(cfg.get_openrouter_fallbacks(), custom.as_slice());
    }

    #[test]
    fn provider_config_anthropic_beta_features_round_trip() {
        let mut cfg = ProviderConfig::default();
        let features = vec![
            "interleaved-thinking-2025-05-14".to_string(),
            "prompt-caching-2024-07-31".to_string(),
        ];
        cfg.set_anthropic_beta_features(features.clone()).unwrap();
        assert_eq!(cfg.get_anthropic_beta_headers(), features);
    }

    #[test]
    fn provider_config_with_credentials_stores_api_key_in_memory() {
        let cfg = ProviderConfig::with_credentials(
            Some("sk-should-be-kept-in-memory".to_string()),
            Some("deepseek-v3.1".to_string()),
            Some("http://local-llm:8080".to_string()),
        );
        assert_eq!(cfg.base_url.as_deref(), Some("http://local-llm:8080"));
        assert_eq!(cfg.get_model(cfg.active_provider()), Some("deepseek-v3.1"));
        assert_eq!(cfg.api_key(), Some("sk-should-be-kept-in-memory"));
    }

    #[test]
    fn provider_config_with_credentials_handles_none_values() {
        let cfg = ProviderConfig::with_credentials(None, None, None);
        assert!(cfg.base_url.is_none());
        assert!(cfg.api_key.is_none());
        assert_eq!(cfg.active_provider(), "openai");
        assert!(cfg.config.provider_models.is_empty());
    }

    #[test]
    fn provider_config_set_api_key_overrides_and_clears() {
        let mut cfg = ProviderConfig::with_credentials(
            Some("first-key".to_string()),
            None,
            None,
        );
        assert_eq!(cfg.api_key(), Some("first-key"));

        cfg.set_api_key(Some("rotated-key".to_string()));
        assert_eq!(cfg.api_key(), Some("rotated-key"));

        cfg.set_api_key(None);
        assert!(cfg.api_key().is_none());
    }

    #[test]
    fn irvin_config_file_default_is_empty_but_valid() {
        let file = IrvinConfigFile::default();
        assert_eq!(file.llm.active_provider, "openai");
        assert!(file.llm.configured_providers.is_empty());
    }

    #[test]
    fn llm_config_survives_json_round_trip() {
        let original = LLMConfig::default();
        let serialized = serde_json::to_string(&original).expect("serialize");
        let restored: LLMConfig = serde_json::from_str(&serialized).expect("deserialize");
        assert_eq!(original.active_provider, restored.active_provider);
        assert_eq!(original.timeout_seconds, restored.timeout_seconds);
        assert_eq!(original.max_retries, restored.max_retries);
        assert_eq!(original.openrouter_fallbacks, restored.openrouter_fallbacks);
        assert_eq!(
            original.anthropic_beta_features,
            restored.anthropic_beta_features
        );
    }

    #[test]
    fn llm_config_deserializes_with_missing_optional_fields() {
        let minimal = r#"{
            "active_provider": "deepseek",
            "timeout_seconds": 60,
            "max_retries": 5
        }"#;
        let config: LLMConfig = serde_json::from_str(minimal).expect("deserialize minimal");
        assert_eq!(config.active_provider, "deepseek");
        assert_eq!(config.timeout_seconds, 60);
        assert_eq!(config.max_retries, 5);
        assert!(config.configured_providers.is_empty());
        assert!(config.openrouter_fallbacks.is_empty());
        assert!(config.anthropic_beta_features.is_empty());
        assert!(config.default_streaming);
    }

    #[test]
    fn default_provider_priority_is_one_hundred() {
        assert_eq!(default_provider_priority(), 100);
    }

    #[test]
    fn provider_config_default_options_returns_chat_options_config_projection() {
        let cfg = ProviderConfig::default();
        let opts = cfg.default_options();
        assert!((opts.temperature - 0.7).abs() < f32::EPSILON);
        assert!((opts.top_p - 1.0).abs() < f32::EPSILON);
        assert_eq!(opts.max_tokens, None);
    }
}
