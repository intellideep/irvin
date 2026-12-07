//! Provider and model definitions for the remote catalog.
//!
//! These structures mirror the JSON schema served by the catalog endpoint
//! (`default.json` for the embedded fallback, or a remote URL when
//! `IRVIN_PROVIDER_CATALOG_URL` is set) and provide type-safe access to
//! every piece of configuration the protocol adapters, the generic
//! provider and the smart router need. The catalog is intentionally
//! conservative about defaults: when a field is absent from the JSON the
//! struct either carries an `Option` or a sensible fallback so the rest
//! of the stack never has to panic on missing data.
//!
//! The module is pure data plus a handful of accessors. No I/O happens
//! here; loading, caching and refreshing the catalog is the
//! responsibility of `catalog::loader` and `catalog::mod`.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;

/// Root structure of the remote catalog JSON. The catalog is signed with
/// an optional HMAC so clients can verify integrity before trusting the
/// provider list, and carries a schema version so the engine can reject
/// payloads from a newer catalog format it does not yet understand.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RemoteCatalog {
    /// Schema version. The engine refuses to load a catalog whose
    /// version is higher than the one it was compiled against.
    pub schema_version: u32,
    /// ISO 8601 timestamp of the last catalog update. Used by the
    /// refresh loop to decide whether a new fetch is worth the cost.
    pub updated_at: String,
    /// Optional HMAC signature for integrity verification. When
    /// present, the loader recomputes the signature over the raw JSON
    /// and rejects the catalog on mismatch.
    pub signature: Option<String>,
    /// Defaults applied to every provider that does not carry its own
    /// override. Covers timeouts, retry policy and stream termination
    /// markers.
    pub defaults: CatalogDefaults,
    /// The list of provider definitions. Disabled entries are filtered
    /// out at indexing time so the registry never sees them.
    pub providers: Vec<ProviderDefinition>,
}

/// Defaults applied to every provider that does not carry its own
/// override. The values here are the contract between the catalog
/// maintainer and the engine: changing them changes behaviour across
/// every backend at once, so they should be tuned conservatively.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CatalogDefaults {
    /// Hours between automatic refresh attempts against the remote
    /// catalog URL. A value of zero disables the refresh loop.
    pub refresh_interval_hours: u32,
    /// HTTP request timeout in seconds applied to every outbound call
    /// the provider makes, including chat, streaming and model
    /// discovery requests.
    pub request_timeout_secs: u32,
    /// Maximum retry attempts for transient failures. Combined with
    /// the exponential backoff in `RetryConfig` this determines how
    /// aggressively the resilient provider wrapper hammers a flaky
    /// backend.
    pub max_retries: u32,
    /// SSE stream termination markers keyed by protocol name. When the
    /// adapter sees one of these strings as a `data:` payload it
    /// finalises the stream instead of forwarding the chunk.
    pub stream_done_markers: HashMap<String, String>,
}

/// Definition of a single LLM provider as it appears in the catalog.
/// The struct carries everything the protocol adapter, the HTTP
/// client and the smart router need to talk to the backend: endpoint
/// URLs, authentication scheme, default headers, model metadata and
/// protocol-specific overrides.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProviderDefinition {
    /// Unique identifier for this provider, used as a key in the
    /// registry and in telemetry labels. Must be stable across
    /// catalog versions.
    pub id: String,
    /// Human-readable display name shown in CLI output and logs.
    pub name: String,
    /// Protocol adapter the generic provider should use when
    /// translating chat messages into the wire format this backend
    /// expects.
    pub protocol: ProtocolKind,
    /// Whether this provider is enabled. Disabled entries are skipped
    /// at catalog indexing time and never reach the registry.
    pub enabled: bool,
    /// Routing priority for the smart router. Lower values are tried
    /// first when two providers score identically on every other
    /// dimension.
    pub priority: u32,
    /// Base URL for API requests. May be overridden at runtime by the
    /// environment variable named in `base_url_env` when present.
    pub base_url: String,
    /// Optional environment variable that, when set, replaces
    /// `base_url` at request time. Useful for local development
    /// against a mock server.
    #[serde(default)]
    pub base_url_env: Option<String>,
    /// Path appended to the effective base URL for chat completion
    /// requests. May contain a `{model}` placeholder that the generic
    /// provider substitutes with the active model id (Gemini style).
    pub endpoint_path: String,
    /// Optional separate path for streaming requests when the backend
    /// exposes a different endpoint for SSE. When `None` the adapter
    /// falls back to `endpoint_path`.
    #[serde(default)]
    pub stream_endpoint_path: Option<String>,
    /// Optional endpoint used by the registry to refresh the list of
    /// available models at runtime. When `None` the provider relies
    /// on the static `models` list.
    #[serde(default)]
    pub list_models_endpoint: Option<String>,
    /// Authentication scheme this backend expects. Drives how the
    /// generic provider attaches the API key to outbound requests.
    pub auth: AuthConfig,
    /// Default headers merged into every outbound request before
    /// authentication is applied. Used for vendor-specific headers
    /// like `anthropic-version` or `openai-organization`.
    #[serde(default)]
    pub default_headers: HashMap<String, String>,
    /// Protocol-specific behaviour overrides. Lets the catalog tune
    /// how each adapter serialises messages, tools and response
    /// formats without forking the adapter code.
    #[serde(default)]
    pub chat_overrides: ChatOverrides,
    /// Static list of models this provider exposes. The smart router
    /// and the pricing layer read from here when `dynamic_models` is
    /// not configured.
    #[serde(default)]
    pub models: Vec<ModelDefinition>,
    /// Dynamic model discovery configuration. When set, the registry
    /// fetches the model list at runtime instead of relying on the
    /// static `models` array.
    #[serde(default)]
    pub dynamic_models: Option<DynamicModelsConfig>,
    /// HTTP method override for `ProtocolKind::Custom` endpoints.
    /// Accepts `GET`, `POST`, `PUT`, `DELETE` or `PATCH`. When
    /// `None`, the custom adapter defaults to `POST`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_method: Option<String>,
    /// JSON body template with `{{placeholder}}` tokens for
    /// `ProtocolKind::Custom` endpoints. The adapter substitutes
    /// `{{messages}}`, `{{model}}`, `{{stream}}`, `{{temperature}}`,
    /// `{{max_tokens}}` and `{{content_type}}` at request time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_body_template: Option<String>,
    /// Content-Type header for `ProtocolKind::Custom` endpoints.
    /// Defaults to `application/json` when not set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_content_type: Option<String>,
    /// Extra headers specific to `ProtocolKind::Custom` endpoints,
    /// merged after `default_headers` and before authentication.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_headers: Vec<(String, String)>,
    /// Per-request timeout override in seconds for
    /// `ProtocolKind::Custom` endpoints. When `None`, the catalog
    /// default from `CatalogDefaults::request_timeout_secs` is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_timeout_secs: Option<u64>,
    /// Whether `ProtocolKind::Custom` endpoints should default to
    /// streaming mode when the caller does not specify.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_stream_default: Option<bool>,
    /// Dot-separated path to the string field carrying the response text,
    /// where segments are object keys or array indices, for example
    /// choices.0.message.content. When unset the adapter probes known
    /// response shapes and falls back to a recursive search.
    #[serde(default)]
    pub custom_content_path: Option<String>,
    /// Same as custom_content_path but resolved against each SSE chunk
    /// instead of the full response body.
    #[serde(default)]
    pub custom_stream_content_path: Option<String>,
    /// When true, SSE data lines that are not valid JSON are forwarded as
    /// plain text content instead of being skipped, which allows consuming
    /// endpoints that stream raw text without a JSON envelope.
    #[serde(default)]
    pub custom_raw_text_sse: bool,
}

impl ProviderDefinition {
    /// Return the effective base URL for this provider. When
    /// `base_url_env` is set and the corresponding environment
    /// variable is non-empty, that value wins; otherwise the
    /// catalog-declared `base_url` is used.
    pub fn effective_base_url(&self) -> String {
        if let Some(env_var) = &self.base_url_env {
            if let Ok(url) = std::env::var(env_var) {
                let trimmed = url.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_string();
                }
            }
        }
        self.base_url.clone()
    }

    /// Return the request timeout for this provider. The resolution
    /// order is: `custom_timeout_secs` on the provider definition
    /// first, then the catalog's `request_timeout_secs` when passed
    /// in, and finally a conservative 120-second fallback so callers
    /// without access to the catalog still get a bounded timeout.
    pub fn timeout(&self) -> Duration {
        self.timeout_with_default(120)
    }

    /// Return the request timeout with an explicit catalog default.
    /// The provider-level `custom_timeout_secs` always wins when
    /// present; otherwise `default_secs` is used.
    pub fn timeout_with_default(&self, default_secs: u64) -> Duration {
        Duration::from_secs(self.custom_timeout_secs.unwrap_or(default_secs))
    }

    /// Return the id of the first non-deprecated model in the static
    /// list, or `None` when the provider carries no usable model.
    /// Dynamic providers rely on the registry to populate the list
    /// before calling this method.
    pub fn default_model(&self) -> Option<&str> {
        self.models
            .iter()
            .find(|m| !m.deprecated.unwrap_or(false))
            .map(|m| m.id.as_str())
    }

    /// Return every non-deprecated model in declaration order. This
    /// is the list the smart router scores against and the list the
    /// registry exposes through `available_models`.
    pub fn active_models(&self) -> Vec<&ModelDefinition> {
        self.models
            .iter()
            .filter(|m| !m.deprecated.unwrap_or(false))
            .collect()
    }

    /// Resolve a model id or alias to the underlying definition.
    /// Returns `None` when the identifier does not match any known
    /// model and the provider does not advertise dynamic discovery.
    pub fn find_model(&self, id_or_alias: &str) -> Option<&ModelDefinition> {
        self.models.iter().find(|m| {
            m.id == id_or_alias || m.aliases.iter().any(|a| a == id_or_alias)
        })
    }

    /// Return `true` when this provider is expected to resolve models
    /// at runtime (Ollama, OpenRouter with dynamic listing, etc.).
    pub fn has_dynamic_models(&self) -> bool {
        self.dynamic_models.is_some()
    }
}

/// Protocol adapter the generic provider should use. Each variant
/// maps to a concrete implementation of `ProtocolAdapter` in the
/// `adapters` module.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolKind {
    /// OpenAI-compatible chat completions API. Covers OpenAI itself
    /// plus DeepSeek, OpenRouter, Qwen (DashScope), Ollama, Together
    /// AI, Groq and any other backend that speaks the same JSON
    /// shape.
    #[serde(alias = "openai_compatible")]
    OpenAiCompatible,
    /// Anthropic Messages API with its distinct `content` blocks,
    /// cache control headers and thinking tokens.
    Anthropic,
    /// Google Gemini API with its `contents`/`parts` shape and
    /// function calling format.
    Gemini,
    /// Fully custom endpoint where the catalog supplies a body
    /// template and the adapter performs placeholder substitution
    /// without assuming any particular response shape.
    Custom,
}

/// Authentication scheme a provider expects on inbound requests. The
/// generic provider reads this at request time and attaches the API
/// key (resolved via `KeyManager` or an explicit override) in the
/// right place: header, query parameter or bearer token.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AuthConfig {
    /// Standard `Authorization: Bearer <key>` header.
    Bearer {
        /// Environment variable the engine checks before falling
        /// back to the keyring. Conventional names are
        /// `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, etc.
        env_var: String,
        /// Logical name used as the key in the encrypted keyring.
        keyring_name: String,
    },
    /// Custom header authentication, used by Anthropic
    /// (`x-api-key`) and a handful of other backends.
    Header {
        /// Header name, for example `x-api-key` or
        /// `X-Auth-Token`.
        header_name: String,
        /// Environment variable consulted before the keyring.
        env_var: String,
        /// Keyring name used for persistent storage.
        keyring_name: String,
    },
    /// Query parameter authentication, used by Gemini
    /// (`?key=<token>`) and some on-prem inference servers.
    QueryParam {
        /// Query parameter name, for example `key` or `api_key`.
        param_name: String,
        /// Environment variable consulted before the keyring.
        env_var: String,
        /// Keyring name used for persistent storage.
        keyring_name: String,
    },
    /// No authentication required. Typical for local Ollama
    /// instances and air-gapped inference servers.
    None,
}

impl AuthConfig {
    /// Return the keyring name when this auth scheme stores secrets
    /// persistently, or `None` for `AuthConfig::None`.
    pub fn keyring_name(&self) -> Option<&str> {
        match self {
            Self::Bearer { keyring_name, .. }
            | Self::Header { keyring_name, .. }
            | Self::QueryParam { keyring_name, .. } => Some(keyring_name),
            Self::None => None,
        }
    }

    /// Return the environment variable name the engine should
    /// consult before falling back to the keyring, or `None` for
    /// `AuthConfig::None`. This is the bridge between the catalog
    /// and `KeyManager::get_key_with_env`, which walks the full
    /// resolution chain: explicit override, keyring, then env var.
    pub fn env_var(&self) -> Option<&str> {
        match self {
            Self::Bearer { env_var, .. }
            | Self::Header { env_var, .. }
            | Self::QueryParam { env_var, .. } => Some(env_var),
            Self::None => None,
        }
    }

    /// Return `true` when this scheme expects a secret at all.
    /// `AuthConfig::None` returns `false`; every other variant
    /// returns `true`.
    pub fn requires_secret(&self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Protocol-specific behaviour overrides. The catalog uses this
/// struct to tune how each adapter serialises messages, tools and
/// response formats without having to fork the adapter code for
/// every minor vendor quirk.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ChatOverrides {
    /// When `true`, system-role messages are sent as regular user
    /// messages. Required by a few OpenAI-compatible backends that
    /// do not honour the `system` role.
    #[serde(default)]
    pub system_as_message: bool,
    /// Tool format variant. Accepted values are `openai`,
    /// `anthropic`, `gemini` and the empty string (no tool
    /// support). The adapter consults this to decide how to
    /// serialise `Tool` definitions in the request body.
    #[serde(default)]
    pub tool_format: String,
    /// Field name inside the response message that carries the
    /// model's reasoning trace. Used by DeepSeek R1
    /// (`reasoning_content`) and compatible backends.
    #[serde(default)]
    pub reasoning_content_field: Option<String>,
    /// Field name that carries thinking tokens for Anthropic and
    /// Gemini models with extended reasoning. The adapter surfaces
    /// it on `ChatResponse::reasoning_content`.
    #[serde(default)]
    pub thinking_field: Option<String>,
    /// Whether the backend accepts `response_format: {type:
    /// "json_object"}`. When `false` the adapter silently drops
    /// JSON mode requests instead of sending a payload the
    /// backend would reject.
    #[serde(default)]
    pub supports_response_format_json: bool,
    /// Whether the backend accepts the stricter `json_schema`
    /// response format with an attached schema. Only a subset of
    /// OpenAI-compatible providers honour this.
    #[serde(default)]
    pub supports_response_format_schema: bool,
    /// Whether the backend supports prompt caching via
    /// `cache_control` markers on individual message blocks.
    /// Anthropic is the primary consumer of this flag.
    #[serde(default)]
    pub supports_cache_control: bool,
    /// Conditional beta headers. Each entry carries a condition
    /// string the adapter evaluates at request time; when the
    /// condition matches, the corresponding header is attached.
    #[serde(default)]
    pub beta_headers: Vec<BetaHeader>,
    /// Extra body fields merged into every chat request. A `null`
    /// value removes a field the adapter would otherwise add,
    /// which is useful for backends that reject unknown keys.
    #[serde(default)]
    pub body_extra: HashMap<String, serde_json::Value>,
    /// Ordered list of fallback model ids. When the primary model
    /// returns a retryable error the adapter walks this list and
    /// re-issues the request against the first healthy fallback.
    #[serde(default)]
    pub fallback_models: Vec<String>,
    /// Token count above which the adapter automatically enables
    /// prompt caching on backends that support it. Used by Gemini
    /// to opt in to context caching on long prompts.
    #[serde(default)]
    pub auto_cache_threshold_tokens: Option<usize>,
}

/// A conditional beta header. The `condition` field is an
/// expression evaluated by the adapter at request time; when it
/// matches, the `value` is sent as a header with the name implied
/// by the surrounding context (for Anthropic: `anthropic-beta`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BetaHeader {
    /// Condition expression. The exact grammar is adapter-specific;
    /// the Anthropic adapter accepts feature-flag names like
    /// `interleaved-thinking-2025-05-14`.
    pub condition: String,
    /// Header value sent when the condition matches.
    pub value: String,
}

/// Static definition of a single model exposed by a provider. The
/// fields here are the source of truth for the smart router's
/// capability scoring, the registry's pricing calculations and the
/// accounting layer's cost estimation.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelDefinition {
    /// Model identifier sent to the backend in the `model` field of
    /// the request body.
    pub id: String,
    /// Human-readable name shown in CLI output and telemetry.
    pub name: String,
    /// Alternative identifiers that resolve to this model. Used by
    /// `ProviderDefinition::find_model` so callers can refer to
    /// `gpt-4o-mini` or `gpt-4o-mini-2024-07-18` interchangeably.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Maximum context window in tokens, including both prompt and
    /// completion. The smart router uses this to score candidates
    /// for long-context tasks.
    pub max_context: usize,
    /// Maximum output tokens the model can produce in a single
    /// request. Drives the `max_tokens` default in `ChatOptions`.
    pub max_output: usize,
    /// Whether the model accepts tool definitions and can produce
    /// tool calls in its response.
    pub supports_tools: bool,
    /// Whether the model supports Server-Sent Events streaming.
    pub supports_streaming: bool,
    /// Whether the model accepts image input alongside text.
    pub supports_vision: bool,
    /// Whether the model has native web search grounding.
    pub supports_web_search: bool,
    /// Cost per 1M input (prompt) tokens in USD.
    pub input_cost_per_1m: f64,
    /// Cost per 1M output (completion) tokens in USD.
    pub output_cost_per_1m: f64,
    /// Cost per 1M cache-read tokens in USD, when the provider
    /// supports prompt caching. `None` for backends that do not
    /// expose cache pricing (most OpenAI-compatible providers).
    #[serde(default)]
    pub cache_read_cost_per_1m: Option<f64>,
    /// Cost per 1M cache-write tokens in USD, when the provider
    /// charges for cache population.
    #[serde(default)]
    pub cache_write_cost_per_1m: Option<f64>,
    /// Knowledge cutoff date in ISO 8601 format. Displayed in CLI
    /// output so users know when the model's training data ends.
    #[serde(default)]
    pub knowledge_cutoff: Option<String>,
    /// Release date in ISO 8601 format. Used by the smart router
    /// to prefer newer models when two candidates score equally.
    #[serde(default)]
    pub release_date: Option<String>,
    /// Whether this model is deprecated. Deprecated models are
    /// excluded from `active_models` and from the smart router's
    /// candidate pool but remain in the catalog for historical
    /// reference and for callers that pin to a specific id.
    #[serde(default)]
    pub deprecated: Option<bool>,
}

impl ModelDefinition {
    /// Return `true` when the model exposes at least one cache
    /// pricing field, meaning the provider supports prompt caching
    /// for it and the accounting layer should track cache tokens.
    pub fn supports_cache(&self) -> bool {
        self.cache_read_cost_per_1m.is_some() || self.cache_write_cost_per_1m.is_some()
    }

    /// Return `true` when this model should be hidden from
    /// candidate selection. A model is inactive when the catalog
    /// marks it deprecated.
    pub fn is_deprecated(&self) -> bool {
        self.deprecated.unwrap_or(false)
    }

    /// Return `true` when the given id matches this model's
    /// primary identifier or any of its aliases.
    pub fn matches(&self, id_or_alias: &str) -> bool {
        self.id == id_or_alias || self.aliases.iter().any(|a| a == id_or_alias)
    }
}

/// Configuration for dynamic model discovery. When present on a
/// `ProviderDefinition`, the registry fetches the model list at
/// runtime instead of relying on the static `models` array. This is
/// the mechanism Ollama and OpenRouter use to expose their full
/// catalogue without the engine having to ship a hard-coded list.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DynamicModelsConfig {
    /// Source type identifier. The registry dispatches on this
    /// string to pick the right fetcher; currently supported
    /// values are `ollama_tags` and `openrouter_list`.
    pub source: String,
    /// Endpoint path appended to the effective base URL to fetch
    /// the model list. The response shape is source-specific.
    pub list_endpoint: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Default for ProviderDefinition {
        fn default() -> Self {
            Self {
                id: "test-provider".to_string(),
                name: "Test Provider".to_string(),
                protocol: ProtocolKind::OpenAiCompatible,
                enabled: true,
                priority: 100,
                base_url: "http://localhost".to_string(),
                base_url_env: None,
                endpoint_path: "/v1/chat".to_string(),
                stream_endpoint_path: None,
                list_models_endpoint: None,
                auth: AuthConfig::None,
                default_headers: std::collections::HashMap::new(),
                chat_overrides: ChatOverrides::default(),
                models: Vec::new(),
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
    }

    fn sample_provider() -> ProviderDefinition {
        ProviderDefinition {
            id: "test-provider".to_string(),
            name: "Test Provider".to_string(),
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
            models: vec![
                ModelDefinition {
                    id: "model-a".to_string(),
                    name: "Model A".to_string(),
                    aliases: vec!["alias-a".to_string()],
                    max_context: 8_000,
                    max_output: 1_000,
                    supports_tools: true,
                    supports_streaming: true,
                    supports_vision: false,
                    supports_web_search: false,
                    input_cost_per_1m: 0.5,
                    output_cost_per_1m: 1.5,
                    cache_read_cost_per_1m: Some(0.25),
                    cache_write_cost_per_1m: None,
                    knowledge_cutoff: Some("2025-01".to_string()),
                    release_date: Some("2024-06".to_string()),
                    deprecated: None,
                },
                ModelDefinition {
                    id: "model-b".to_string(),
                    name: "Model B (deprecated)".to_string(),
                    aliases: vec![],
                    max_context: 4_000,
                    max_output: 500,
                    supports_tools: false,
                    supports_streaming: true,
                    supports_vision: false,
                    supports_web_search: false,
                    input_cost_per_1m: 0.1,
                    output_cost_per_1m: 0.2,
                    cache_read_cost_per_1m: None,
                    cache_write_cost_per_1m: None,
                    knowledge_cutoff: None,
                    release_date: None,
                    deprecated: Some(true),
                },
                ModelDefinition {
                    id: "model-c".to_string(),
                    name: "Model C".to_string(),
                    aliases: vec!["alias-c-1".to_string(), "alias-c-2".to_string()],
                    max_context: 128_000,
                    max_output: 8_000,
                    supports_tools: true,
                    supports_streaming: true,
                    supports_vision: true,
                    supports_web_search: true,
                    input_cost_per_1m: 5.0,
                    output_cost_per_1m: 15.0,
                    cache_read_cost_per_1m: Some(0.5),
                    cache_write_cost_per_1m: Some(3.75),
                    knowledge_cutoff: Some("2025-06".to_string()),
                    release_date: Some("2025-07".to_string()),
                    deprecated: Some(false),
                },
            ],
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

    #[test]
    fn effective_base_url_returns_catalog_value_when_no_env_override() {
        let def = sample_provider();
        assert_eq!(def.effective_base_url(), "https://api.example.com/v1");
    }

    #[test]
    fn effective_base_url_prefers_env_var_when_set() {
        let mut def = sample_provider();
        def.base_url_env = Some("IRVIN_TEST_BASE_URL_DEFINITION_RS".to_string());
        std::env::set_var(
            "IRVIN_TEST_BASE_URL_DEFINITION_RS",
            "http://localhost:11434/v1",
        );
        assert_eq!(def.effective_base_url(), "http://localhost:11434/v1");
        std::env::remove_var("IRVIN_TEST_BASE_URL_DEFINITION_RS");
    }

    #[test]
    fn effective_base_url_ignores_empty_env_var() {
        let mut def = sample_provider();
        def.base_url_env = Some("IRVIN_TEST_EMPTY_BASE_URL".to_string());
        std::env::set_var("IRVIN_TEST_EMPTY_BASE_URL", "   ");
        assert_eq!(
            def.effective_base_url(),
            "https://api.example.com/v1",
            "whitespace-only env var must not override catalog base_url"
        );
        std::env::remove_var("IRVIN_TEST_EMPTY_BASE_URL");
    }

    #[test]
    fn effective_base_url_falls_back_when_env_var_missing() {
        let mut def = sample_provider();
        def.base_url_env = Some("IRVIN_TEST_MISSING_BASE_URL_DOES_NOT_EXIST".to_string());
        assert_eq!(def.effective_base_url(), "https://api.example.com/v1");
    }

    #[test]
    fn timeout_uses_custom_timeout_when_set() {
        let mut def = sample_provider();
        def.custom_timeout_secs = Some(45);
        assert_eq!(def.timeout(), Duration::from_secs(45));
    }

    #[test]
    fn timeout_defaults_to_120_seconds_when_custom_not_set() {
        let def = sample_provider();
        assert_eq!(def.timeout(), Duration::from_secs(120));
    }

    #[test]
    fn timeout_with_default_respects_catalog_default() {
        let def = sample_provider();
        assert_eq!(def.timeout_with_default(30), Duration::from_secs(30));
    }

    #[test]
    fn timeout_with_default_prefers_custom_over_catalog() {
        let mut def = sample_provider();
        def.custom_timeout_secs = Some(60);
        assert_eq!(def.timeout_with_default(30), Duration::from_secs(60));
    }

    #[test]
    fn default_model_returns_first_non_deprecated() {
        let def = sample_provider();
        assert_eq!(def.default_model(), Some("model-a"));
    }

    #[test]
    fn default_model_returns_none_when_all_deprecated() {
        let mut def = sample_provider();
        for m in &mut def.models {
            m.deprecated = Some(true);
        }
        assert_eq!(def.default_model(), None);
    }

    #[test]
    fn default_model_returns_none_when_no_models() {
        let mut def = sample_provider();
        def.models.clear();
        assert_eq!(def.default_model(), None);
    }

    #[test]
    fn active_models_filters_deprecated_entries() {
        let def = sample_provider();
        let active_ids: Vec<&str> = def.active_models().iter().map(|m| m.id.as_str()).collect();
        assert_eq!(active_ids, vec!["model-a", "model-c"]);
    }

    #[test]
    fn find_model_matches_primary_id() {
        let def = sample_provider();
        let found = def.find_model("model-a").expect("must find by id");
        assert_eq!(found.id, "model-a");
    }

    #[test]
    fn find_model_matches_any_alias() {
        let def = sample_provider();
        let found = def.find_model("alias-c-2").expect("must find by alias");
        assert_eq!(found.id, "model-c");
    }

    #[test]
    fn find_model_returns_none_for_unknown_identifier() {
        let def = sample_provider();
        assert!(def.find_model("does-not-exist").is_none());
    }

    #[test]
    fn has_dynamic_models_reflects_config_presence() {
        let mut def = sample_provider();
        assert!(!def.has_dynamic_models());

        def.dynamic_models = Some(DynamicModelsConfig {
            source: "ollama_tags".to_string(),
            list_endpoint: "/api/tags".to_string(),
        });
        assert!(def.has_dynamic_models());
    }

    #[test]
    fn auth_config_bearer_exposes_keyring_and_env_var() {
        let auth = AuthConfig::Bearer {
            env_var: "OPENAI_API_KEY".to_string(),
            keyring_name: "openai".to_string(),
        };
        assert_eq!(auth.keyring_name(), Some("openai"));
        assert_eq!(auth.env_var(), Some("OPENAI_API_KEY"));
        assert!(auth.requires_secret());
    }

    #[test]
    fn auth_config_header_exposes_all_fields() {
        let auth = AuthConfig::Header {
            header_name: "x-api-key".to_string(),
            env_var: "ANTHROPIC_API_KEY".to_string(),
            keyring_name: "anthropic".to_string(),
        };
        assert_eq!(auth.keyring_name(), Some("anthropic"));
        assert_eq!(auth.env_var(), Some("ANTHROPIC_API_KEY"));
        assert!(auth.requires_secret());
    }

    #[test]
    fn auth_config_query_param_exposes_all_fields() {
        let auth = AuthConfig::QueryParam {
            param_name: "key".to_string(),
            env_var: "GEMINI_API_KEY".to_string(),
            keyring_name: "gemini".to_string(),
        };
        assert_eq!(auth.keyring_name(), Some("gemini"));
        assert_eq!(auth.env_var(), Some("GEMINI_API_KEY"));
        assert!(auth.requires_secret());
    }

    #[test]
    fn auth_config_none_exposes_nothing() {
        let auth = AuthConfig::None;
        assert_eq!(auth.keyring_name(), None);
        assert_eq!(auth.env_var(), None);
        assert!(!auth.requires_secret());
    }

    #[test]
    fn protocol_kind_serializes_as_snake_case() {
        let json = serde_json::to_string(&ProtocolKind::OpenAiCompatible).expect("serialize");
        assert_eq!(json, r#""open_ai_compatible""#);

        let json = serde_json::to_string(&ProtocolKind::Anthropic).expect("serialize");
        assert_eq!(json, r#""anthropic""#);

        let json = serde_json::to_string(&ProtocolKind::Gemini).expect("serialize");
        assert_eq!(json, r#""gemini""#);

        let json = serde_json::to_string(&ProtocolKind::Custom).expect("serialize");
        assert_eq!(json, r#""custom""#);
    }

    #[test]
    fn protocol_kind_round_trips_through_json() {
        let variants = [
            ProtocolKind::OpenAiCompatible,
            ProtocolKind::Anthropic,
            ProtocolKind::Gemini,
            ProtocolKind::Custom,
        ];
        for original in variants {
            let json = serde_json::to_string(&original).expect("serialize");
            let restored: ProtocolKind = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(original, restored);
        }
    }

    #[test]
    fn model_definition_supports_cache_detects_either_field() {
        let mut model = sample_provider().models[0].clone();
        assert!(model.supports_cache(), "read-only cache must be detected");

        model.cache_read_cost_per_1m = None;
        model.cache_write_cost_per_1m = Some(3.75);
        assert!(model.supports_cache(), "write-only cache must be detected");

        model.cache_write_cost_per_1m = None;
        assert!(!model.supports_cache(), "no cache fields must be detected");
    }

    #[test]
    fn model_definition_is_deprecated_defaults_to_false() {
        let mut model = sample_provider().models[0].clone();
        assert!(!model.is_deprecated());
        model.deprecated = Some(true);
        assert!(model.is_deprecated());
    }

    #[test]
    fn model_definition_matches_accepts_id_and_aliases() {
        let model = sample_provider().models[2].clone();
        assert!(model.matches("model-c"));
        assert!(model.matches("alias-c-1"));
        assert!(model.matches("alias-c-2"));
        assert!(!model.matches("other"));
    }

    #[test]
    fn chat_overrides_default_is_empty() {
        let overrides = ChatOverrides::default();
        assert!(!overrides.system_as_message);
        assert!(overrides.tool_format.is_empty());
        assert!(overrides.reasoning_content_field.is_none());
        assert!(overrides.thinking_field.is_none());
        assert!(!overrides.supports_response_format_json);
        assert!(!overrides.supports_response_format_schema);
        assert!(!overrides.supports_cache_control);
        assert!(overrides.beta_headers.is_empty());
        assert!(overrides.body_extra.is_empty());
        assert!(overrides.fallback_models.is_empty());
        assert!(overrides.auto_cache_threshold_tokens.is_none());
    }

    #[test]
    fn provider_definition_round_trips_through_json() {
        let original = sample_provider();
        let json = serde_json::to_string(&original).expect("serialize");
        let restored: ProviderDefinition = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(original.id, restored.id);
        assert_eq!(original.protocol, restored.protocol);
        assert_eq!(original.models.len(), restored.models.len());
        assert_eq!(
            original.models[0].cache_read_cost_per_1m,
            restored.models[0].cache_read_cost_per_1m
        );
        assert_eq!(
            original.models[2].cache_write_cost_per_1m,
            restored.models[2].cache_write_cost_per_1m
        );
    }

    #[test]
    fn remote_catalog_deserializes_minimal_payload() {
        let json = r#"{
            "schema_version": 1,
            "updated_at": "2026-10-17T00:00:00Z",
            "signature": null,
            "defaults": {
                "refresh_interval_hours": 24,
                "request_timeout_secs": 30,
                "max_retries": 3,
                "stream_done_markers": {}
            },
            "providers": []
        }"#;
        let catalog: RemoteCatalog = serde_json::from_str(json).expect("deserialize");
        assert_eq!(catalog.schema_version, 1);
        assert_eq!(catalog.defaults.request_timeout_secs, 30);
        assert!(catalog.providers.is_empty());
    }

    #[test]
    fn auth_config_serializes_with_tag() {
        let auth = AuthConfig::Bearer {
            env_var: "OPENAI_API_KEY".to_string(),
            keyring_name: "openai".to_string(),
        };
        let json = serde_json::to_string(&auth).expect("serialize");
        assert!(json.contains(r#""kind":"bearer""#));
        assert!(json.contains(r#""env_var":"OPENAI_API_KEY""#));
        assert!(json.contains(r#""keyring_name":"openai""#));
    }

    #[test]
    fn auth_config_deserializes_none_variant() {
        let json = r#"{"kind":"none"}"#;
        let auth: AuthConfig = serde_json::from_str(json).expect("deserialize");
        assert!(matches!(auth, AuthConfig::None));
    }

    #[test]
    fn dynamic_models_config_carries_source_and_endpoint() {
        let config = DynamicModelsConfig {
            source: "ollama_tags".to_string(),
            list_endpoint: "/api/tags".to_string(),
        };
        let json = serde_json::to_string(&config).expect("serialize");
        let restored: DynamicModelsConfig = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.source, "ollama_tags");
        assert_eq!(restored.list_endpoint, "/api/tags");
    }

    #[test]
    fn provider_definition_with_custom_fields_serializes_correctly() {
        let mut def = sample_provider();
        def.protocol = ProtocolKind::Custom;
        def.custom_method = Some("POST".to_string());
        def.custom_body_template =
            Some(r#"{"messages":{{messages}},"model":"{{model}}"}"#.to_string());
        def.custom_content_type = Some("application/json".to_string());
        def.custom_timeout_secs = Some(60);
        def.custom_stream_default = Some(true);

        let json = serde_json::to_string(&def).expect("serialize");
        assert!(json.contains(r#""custom_method":"POST""#));
        assert!(json.contains(r#""custom_timeout_secs":60"#));
        assert!(json.contains(r#""custom_stream_default":true"#));

        let restored: ProviderDefinition = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.custom_method.as_deref(), Some("POST"));
        assert_eq!(restored.custom_timeout_secs, Some(60));
        assert_eq!(restored.custom_stream_default, Some(true));
    }

    #[test]
    fn beta_header_round_trips_through_json() {
        let header = BetaHeader {
            condition: "interleaved-thinking".to_string(),
            value: "interleaved-thinking-2025-05-14".to_string(),
        };
        let json = serde_json::to_string(&header).expect("serialize");
        let restored: BetaHeader = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.condition, "interleaved-thinking");
        assert_eq!(restored.value, "interleaved-thinking-2025-05-14");
    }
}
