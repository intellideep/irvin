//! Core traits and types for the LLM provider abstraction layer.
//!
//! This module defines the unified interface that every LLM provider must
//! implement, covering synchronous and streaming chat completions, tool
//! calling, dynamic model switching and cost estimation. The design is
//! provider-agnostic so that the smart router, the resilient wrapper and
//! the accounting layer can operate on any backend through the same trait
//! object.
//!
//! Every provider implementation is required to be `Send + Sync` so it can
//! be shared across async tasks via `Arc`. Streaming responses are delivered
//! as a pinned, boxed `Stream` of `StreamChunk` items, which the caller
//! consumes incrementally. Errors carry enough context for the retry layer
//! to decide whether a transient failure is worth retrying with exponential
//! backoff.

use async_trait::async_trait;
use futures::Stream;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::pin::Pin;
use std::time::Duration;
use thiserror::Error;

/// Errors produced by LLM provider operations. Each variant carries enough
/// context for the caller to decide whether the failure is transient and
/// how to surface it to the end user.
#[derive(Error, Debug, Clone)]
pub enum ProviderError {
    /// Authentication or authorization failure returned by the upstream
    /// API, typically HTTP 401 or 403.
    #[error("Authentication failed: {message}{}", status_code.map(|c| format!(" (HTTP {})", c)).unwrap_or_default())]
    Auth {
        /// Human-readable message from the provider.
        message: String,
        /// HTTP status code when available.
        status_code: Option<u16>,
    },

    /// The provider rejected the request because the caller exceeded a
    /// rate limit. The optional `retry_after` duration comes from the
    /// `Retry-After` header when the upstream supplies one.
    #[error("Rate limit exceeded: {message}{}", retry_after.map(|d| format!(" (retry after {:?})", d)).unwrap_or_default())]
    RateLimit {
        /// Human-readable message from the provider.
        message: String,
        /// Suggested delay before retrying.
        retry_after: Option<Duration>,
    },

    /// The requested model identifier does not exist or is not available
    /// in the caller's region or tier.
    #[error("Model not found: {model} - {message}")]
    ModelNotFound {
        /// Identifier of the model that was requested.
        model: String,
        /// Human-readable message from the provider.
        message: String,
    },

    /// The combined prompt and requested output exceed the model's context
    /// window.
    #[error("Context length exceeded: used {used} tokens, max {max}")]
    ContextLengthExceeded {
        /// Number of tokens consumed by the request.
        used: usize,
        /// Maximum context window of the active model.
        max: usize,
    },

    /// A transport-level failure such as a DNS resolution error, a TLS
    /// handshake timeout or a connection reset. The `retryable` flag
    /// indicates whether the retry layer should attempt the call again.
    #[error("Network error: {message} (retryable: {retryable})")]
    Network {
        /// Human-readable description of the failure.
        message: String,
        /// Whether this error is transient and safe to retry.
        retryable: bool,
    },

    /// The provider returned a response that could not be parsed into the
    /// expected shape, for example malformed JSON or a missing required
    /// field.
    #[error("Invalid response: {message}")]
    InvalidResponse {
        /// Description of the parsing or validation failure.
        message: String,
    },

    /// The upstream API returned a 5xx server error.
    #[error("Server error {status_code}: {message}")]
    ServerError {
        /// HTTP status code in the 5xx range.
        status_code: u16,
        /// Human-readable message from the provider.
        message: String,
    },

    /// A streaming response was interrupted before completion, for example
    /// due to a network drop or a server-side timeout.
    #[error("Stream interrupted: {message}")]
    StreamInterrupted {
        /// Description of the interruption.
        message: String,
    },

    /// The provider is misconfigured, for example a required base URL is
    /// missing or a body template is not valid JSON.
    #[error("Configuration error: {message}")]
    Config {
        /// Description of the misconfiguration.
        message: String,
    },

    /// The provider cannot be used because a prerequisite is missing,
    /// typically an API key or a base URL.
    #[error("Provider not configured: {provider} - {message}")]
    NotConfigured {
        /// Identifier of the unconfigured provider.
        provider: String,
        /// Human-readable message with setup instructions.
        message: String,
    },

    /// The HTTP request exceeded the configured timeout before the
    /// provider responded.
    #[error("Request timed out after {timeout:?}")]
    Timeout {
        /// Duration that elapsed before the timeout fired.
        timeout: Duration,
    },

    /// A tool call made by the model failed during execution, for example
    /// because the tool returned an error or the arguments were invalid.
    #[error("Tool error: {tool_name} - {message}")]
    ToolError {
        /// Name of the tool that failed.
        tool_name: String,
        /// Description of the failure.
        message: String,
    },

    /// An unexpected internal error that should not happen in production.
    /// Reserved for defensive assertions and unreachable code paths.
    #[error("Internal error: {0}")]
    Internal(String),
}

impl ProviderError {
    /// Return `true` when the error is transient and the retry layer
    /// should attempt the call again after a backoff delay.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::RateLimit { .. }
                | Self::Network {
                    retryable: true, ..
                }
                | Self::ServerError { .. }
                | Self::Timeout { .. }
        )
    }

    /// Return the suggested retry delay when the provider supplied one,
    /// typically through the `Retry-After` header on a 429 response.
    #[must_use]
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::RateLimit { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    /// Return the HTTP status code embedded in the error, when available.
    /// Useful for telemetry and for mapping provider errors to HTTP
    /// responses at the FFI boundary.
    #[must_use]
    pub fn status_code(&self) -> Option<u16> {
        match self {
            Self::Auth { status_code, .. } => *status_code,
            Self::ServerError { status_code, .. } => Some(*status_code),
            _ => None,
        }
    }
}

/// Result type alias for provider operations.
pub type ProviderResult<T> = std::result::Result<T, ProviderError>;

/// Role of a message participant in a conversation. The four roles match
/// the OpenAI convention that every other provider adapter translates to
/// and from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// System instructions that set the model's behavior.
    System,
    /// A message from the end user.
    User,
    /// A response generated by the model.
    Assistant,
    /// The result of a tool call, fed back to the model.
    Tool,
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::System => write!(f, "system"),
            Self::User => write!(f, "user"),
            Self::Assistant => write!(f, "assistant"),
            Self::Tool => write!(f, "tool"),
        }
    }
}

/// A single message in a conversation. The struct is designed to round-trip
/// through JSON serialization so it can cross the FFI boundary unchanged.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    /// Role of the message sender.
    pub role: Role,
    /// Text content of the message.
    pub content: String,
    /// Optional name for named participants or tool result attribution.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Tool calls made by the assistant when the role is `Assistant`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Tool call identifier this message responds to when the role is `Tool`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    /// Build a system message that sets the model's behavior.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Build a user message.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Build an assistant message with plain text content.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Build a tool result message that feeds the output of a tool call
    /// back to the model.
    #[must_use]
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    /// Build an assistant message that carries one or more tool calls
    /// alongside optional text content.
    #[must_use]
    pub fn assistant_with_tools(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            name: None,
            tool_calls: Some(tool_calls),
            tool_call_id: None,
        }
    }

    /// Return `true` when the message carries no content and no tool
    /// calls. Useful for filtering out placeholder messages before
    /// sending them to the provider.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.tool_calls.as_ref().map_or(true, |tc| tc.is_empty())
    }

    /// Rough token count estimation using the conventional 4 characters
    /// per token heuristic. This is not a substitute for the provider's
    /// tokenizer but is good enough for budget checks and prompt
    /// truncation decisions.
    #[must_use]
    pub fn estimated_tokens(&self) -> usize {
        (self.content.len() + 3) / 4
    }
}

/// Geographic location context for web search results. Providers that
/// support localized search use these coordinates to bias results
/// towards a specific region.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WebSearchLocation {
    /// Latitude in decimal degrees.
    pub latitude: f64,
    /// Longitude in decimal degrees.
    pub longitude: f64,
}

/// Configuration for web search behavior when the provider supports
/// native search grounding. The `enabled` flag lives on `ChatOptions`
/// to avoid two sources of truth; this struct only carries the
/// parameters that tune how the search is performed.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct WebSearchConfig {
    /// Maximum number of search results to include in the model's
    /// context. When `None` the provider uses its own default.
    pub max_results: Option<usize>,
    /// Allowlist of domains the search engine should consider. When
    /// `None` or empty, all domains are eligible.
    pub sources: Option<Vec<String>>,
    /// Geographic context for localized results.
    pub location: Option<WebSearchLocation>,
}

/// Built-in tool types that some providers expose as first-class
/// capabilities rather than user-defined functions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum BuiltinTool {
    /// Native web search with optional configuration.
    WebSearch(WebSearchConfig),
    /// File search across provider-indexed documents.
    FileSearch,
    /// Sandboxed code execution environment.
    CodeInterpreter,
    /// Remote computer control via screenshot and action loop.
    ComputerUse,
}

/// A tool definition that the model can invoke during a chat completion.
/// The `parameters` field carries a JSON Schema object that the provider
/// uses to validate the arguments the model produces.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Tool {
    /// Unique name the model uses to reference this tool.
    pub name: String,
    /// Human-readable description of what the tool does and when to use it.
    pub description: String,
    /// JSON Schema describing the tool's parameters.
    pub parameters: serde_json::Value,
    /// Optional built-in tool type for providers that distinguish them.
    pub builtin: Option<BuiltinTool>,
}

impl Tool {
    /// Build a tool definition from its components.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
            builtin: None,
        }
    }

    /// Build a tool with a JSON object schema from a list of parameter
    /// tuples. Each tuple is `(name, json_type, description, required)`.
    /// This is the most common shape for user-defined tools and avoids
    /// hand-writing JSON Schema boilerplate.
    #[must_use]
    pub fn simple(
        name: impl Into<String>,
        description: impl Into<String>,
        params: Vec<(&str, &str, &str, bool)>,
    ) -> Self {
        let mut properties = serde_json::Map::new();
        let mut required = Vec::new();

        for (param_name, param_type, param_desc, is_required) in params {
            let mut prop = serde_json::Map::new();
            prop.insert(
                "type".to_string(),
                serde_json::Value::String(param_type.to_string()),
            );
            prop.insert(
                "description".to_string(),
                serde_json::Value::String(param_desc.to_string()),
            );
            properties.insert(param_name.to_string(), serde_json::Value::Object(prop));

            if is_required {
                required.push(serde_json::Value::String(param_name.to_string()));
            }
        }

        let mut schema = serde_json::Map::new();
        schema.insert(
            "type".to_string(),
            serde_json::Value::String("object".to_string()),
        );
        schema.insert("properties".to_string(), serde_json::Value::Object(properties));
        if !required.is_empty() {
            schema.insert("required".to_string(), serde_json::Value::Array(required));
        }

        Self::new(name, description, serde_json::Value::Object(schema))
    }
}

/// A tool call produced by the model during a chat completion. The
/// `arguments` field is a JSON string that the caller must parse into
/// the expected shape before executing the tool.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    /// Unique identifier assigned by the provider. Must be echoed back
    /// in the `tool_call_id` field of the corresponding `Tool` message.
    pub id: String,
    /// Name of the tool the model wants to invoke.
    pub name: String,
    /// Tool arguments as a JSON string.
    pub arguments: String,
}

impl ToolCall {
    /// Parse the arguments string into the expected type. Returns a
    /// `serde_json::Error` when the JSON is malformed or does not match
    /// the target shape.
    pub fn parse_arguments<T: for<'de> Deserialize<'de>>(
        &self,
    ) -> std::result::Result<T, serde_json::Error> {
        serde_json::from_str(&self.arguments)
    }
}

/// Options for a chat completion request. Every field has a sensible
/// default so callers only need to override what they care about.
#[derive(Debug, Clone)]
pub struct ChatOptions {
    /// Sampling temperature. Zero produces deterministic output; values
    /// above one increase randomness. Clamped to 0.0–2.0 by the builder.
    pub temperature: f32,
    /// Top-p nucleus sampling threshold. The model keeps the smallest
    /// set of tokens whose cumulative probability exceeds this value.
    pub top_p: f32,
    /// Hard cap on the number of output tokens. When `None` the
    /// provider uses the model's default.
    pub max_tokens: Option<usize>,
    /// Stop sequences that halt generation when produced by the model.
    pub stop: Vec<String>,
    /// Frequency penalty applied to tokens that already appear in the
    /// completion, reducing repetition. Range: -2.0 to 2.0.
    pub frequency_penalty: f32,
    /// Presence penalty applied to tokens that appear anywhere in the
    /// context, encouraging the model to introduce new topics. Range:
    /// -2.0 to 2.0.
    pub presence_penalty: f32,
    /// Tools the model is allowed to call during this request.
    pub tools: Vec<Tool>,
    /// Strategy the model uses to decide whether and which tool to call.
    pub tool_choice: ToolChoice,
    /// Whether the provider should stream the response as SSE chunks.
    pub stream: bool,
    /// Random seed for reproducible output when the provider supports it.
    pub seed: Option<u64>,
    /// Provider-specific parameters that do not have a first-class field.
    pub extra: HashMap<String, serde_json::Value>,
    /// Budget for extended thinking tokens on models that support it
    /// (Anthropic Claude, Google Gemini, DeepSeek R1).
    pub thinking_budget_tokens: Option<usize>,
    /// Enable prompt caching on providers that support it (Anthropic
    /// ephemeral cache, OpenAI automatic cache).
    pub enable_prompt_caching: bool,
    /// Response format. Defaults to plain text; set to `Json` with an
    /// optional schema for structured output.
    pub response_format: irvin_core::ResponseFormat,
    /// Enable native web search when the provider supports it.
    pub enable_web_search: bool,
    /// Web search tuning parameters. Only consulted when `enable_web_search`
    /// is `true`.
    pub web_search: Option<WebSearchConfig>,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 1.0,
            max_tokens: None,
            stop: Vec::new(),
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            stream: false,
            seed: None,
            extra: HashMap::new(),
            thinking_budget_tokens: None,
            enable_prompt_caching: false,
            response_format: irvin_core::ResponseFormat::default(),
            enable_web_search: false,
            web_search: None,
        }
    }
}

impl ChatOptions {
    /// Build options tuned for deterministic output (temperature = 0).
    #[must_use]
    pub fn deterministic() -> Self {
        Self {
            temperature: 0.0,
            ..Default::default()
        }
    }

    /// Build options tuned for creative output (temperature = 1.2).
    #[must_use]
    pub fn creative() -> Self {
        Self {
            temperature: 1.2,
            ..Default::default()
        }
    }

    /// Override the sampling temperature, clamped to the 0.0–2.0 range
    /// that every major provider accepts.
    #[must_use]
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = temp.clamp(0.0, 2.0);
        self
    }

    /// Override the maximum number of output tokens.
    #[must_use]
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Replace the tool list.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<Tool>) -> Self {
        self.tools = tools;
        self
    }

    /// Enable or disable streaming.
    #[must_use]
    pub fn with_streaming(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Switch the response format to JSON with an optional schema. When
    /// `strict` is `true` the provider enforces the schema at generation
    /// time and rejects outputs that do not conform.
    #[must_use]
    pub fn with_json_response(mut self, schema: Option<serde_json::Value>, strict: bool) -> Self {
        self.response_format = irvin_core::ResponseFormat::Json { schema, strict };
        self
    }

    /// Enable or disable web search with the default configuration.
    #[must_use]
    pub fn with_web_search(mut self, enabled: bool) -> Self {
        self.enable_web_search = enabled;
        if enabled && self.web_search.is_none() {
            self.web_search = Some(WebSearchConfig::default());
        }
        self
    }

    /// Enable web search with a custom configuration. The `enabled`
    /// flag on `ChatOptions` is set to match the config.
    #[must_use]
    pub fn with_web_search_config(mut self, config: WebSearchConfig) -> Self {
        self.enable_web_search = true;
        self.web_search = Some(config);
        self
    }

    /// Add a provider-specific extra parameter.
    #[must_use]
    pub fn with_extra(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }

    /// Set the thinking budget for models with extended reasoning.
    #[must_use]
    pub fn with_thinking_budget(mut self, tokens: usize) -> Self {
        self.thinking_budget_tokens = Some(tokens);
        self
    }

    /// Enable prompt caching for providers that support it.
    #[must_use]
    pub fn with_prompt_caching(mut self, enabled: bool) -> Self {
        self.enable_prompt_caching = enabled;
        self
    }
}

/// Strategy the model uses to decide whether and which tool to invoke.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// The model decides autonomously whether to call a tool.
    Auto,
    /// The model must not call any tool.
    None,
    /// The model must call the tool with the given name.
    Required(String),
}

impl Default for ToolChoice {
    fn default() -> Self {
        Self::Auto
    }
}

/// A complete chat response from the provider.
#[derive(Debug, Clone)]
pub struct ChatResponse {
    /// The generated message, including any tool calls.
    pub message: Message,
    /// Token usage statistics for billing and budget tracking.
    pub usage: TokenUsage,
    /// Model identifier that generated this response. May differ from
    /// the requested model when the provider routes to a fallback.
    pub model: String,
    /// Reason the generation stopped: `stop`, `length`, `tool_calls`
    /// or `content_filter`.
    pub finish_reason: Option<String>,
    /// Wall-clock time between sending the request and receiving the
    /// complete response.
    pub latency: Duration,
    /// Provider-specific metadata that does not fit into any other
    /// field, such as request IDs or debug flags.
    pub metadata: HashMap<String, String>,
    /// Extended thinking content produced by reasoning models
    /// (Anthropic Claude with thinking, DeepSeek R1, Gemini with
    /// thought). `None` when the model does not expose its reasoning.
    pub reasoning_content: Option<String>,
}

impl ChatResponse {
    /// Return the text content of the assistant's message.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.message.content
    }

    /// Return `true` when the response includes at least one tool call.
    #[must_use]
    pub fn has_tool_calls(&self) -> bool {
        self.message
            .tool_calls
            .as_ref()
            .map_or(false, |tc| !tc.is_empty())
    }

    /// Borrow the tool calls, returning an empty slice when none exist.
    #[must_use]
    pub fn tool_calls(&self) -> &[ToolCall] {
        self.message.tool_calls.as_deref().unwrap_or(&[])
    }
}

/// Token usage statistics returned by the provider. The `total_tokens`
/// field is computed as `prompt_tokens + completion_tokens` and does
/// not include cache tokens, which are tracked separately.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUsage {
    /// Number of prompt (input) tokens billed by the provider.
    pub prompt_tokens: usize,
    /// Number of completion (output) tokens billed by the provider.
    pub completion_tokens: usize,
    /// Total tokens (prompt + completion).
    pub total_tokens: usize,
    /// Tokens written to the provider's prompt cache during this
    /// request. Only populated by providers that support cache write
    /// billing (Anthropic).
    pub cache_creation_tokens: Option<usize>,
    /// Tokens served from the provider's prompt cache. Only populated
    /// by providers that support cache read billing (Anthropic, OpenAI,
    /// DeepSeek).
    pub cache_read_tokens: Option<usize>,
}

impl TokenUsage {
    /// Build a usage record from prompt and completion counts. The
    /// `total_tokens` field is derived automatically.
    #[must_use]
    pub fn new(prompt: usize, completion: usize) -> Self {
        Self {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            cache_creation_tokens: None,
            cache_read_tokens: None,
        }
    }

    /// Attach cache token counts to an existing usage record.
    #[must_use]
    pub fn with_cache(mut self, creation: Option<usize>, read: Option<usize>) -> Self {
        self.cache_creation_tokens = creation;
        self.cache_read_tokens = read;
        self
    }

    /// Return `true` when at least one cache field is populated, which
    /// means the provider supports prompt caching for this model.
    #[must_use]
    pub fn has_cache_info(&self) -> bool {
        self.cache_creation_tokens.is_some() || self.cache_read_tokens.is_some()
    }
}

/// A single chunk yielded by a streaming chat completion. The variants
/// cover every piece of information a provider can emit during a
/// stream: incremental text, incremental reasoning, incremental tool
/// call arguments, a final `Done` marker with usage, or an `Error`
/// when the stream breaks.
#[derive(Debug, Clone)]
pub enum StreamChunk {
    /// Incremental text content.
    Content(String),
    /// Incremental reasoning or thinking content from models that
    /// expose their chain of thought.
    Reasoning(String),
    /// Partial or complete tool call information.
    ToolCall(ToolCallDelta),
    /// The stream ended cleanly. Carries the final usage statistics
    /// and finish reason when the provider supplies them.
    Done {
        /// Final token usage for the entire request.
        usage: Option<TokenUsage>,
        /// Reason the generation stopped.
        finish_reason: Option<String>,
    },
    /// An error occurred during streaming.
    Error(ProviderError),
}

/// Partial tool call information emitted during a stream. Fields are
/// `Option` because providers deliver them incrementally: the `id`
/// and `name` typically arrive in the first chunk, while
/// `arguments_delta` fragments arrive in subsequent chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    /// Zero-based index of this tool call within the message's tool
    /// call list.
    pub index: usize,
    /// Tool call identifier. May be `None` in early chunks.
    pub id: Option<String>,
    /// Tool name. May be `None` in early chunks.
    pub name: Option<String>,
    /// Fragment of the JSON arguments string delivered in this chunk.
    pub arguments_delta: Option<String>,
}

/// Type alias for a pinned, boxed stream of chat completion chunks.
pub type ChatStream = Pin<Box<dyn Stream<Item = ProviderResult<StreamChunk>> + Send + 'static>>;

/// Unified trait that every LLM provider must implement. All methods
/// are async except for the pure accessors (`name`, `active_model`,
/// `count_tokens`, `max_context_tokens`, `pricing`, `estimate_cost`).
///
/// Implementations must be `Send + Sync` so the provider can be shared
/// across async tasks via `Arc<dyn LLMProvider>`.
#[async_trait]
pub trait LLMProvider: Send + Sync + std::fmt::Debug {
    /// Provider identifier used as a key in registries and telemetry.
    fn name(&self) -> &str;

    /// Model identifier currently active on this provider instance.
    fn active_model(&self) -> String;

    /// Switch the active model. Returns an error when the requested
    /// model is not available in the provider's catalog and dynamic
    /// model resolution is not enabled.
    fn set_active_model(&mut self, model: &str) -> ProviderResult<()>;

    /// Return every model the provider currently exposes, including
    /// pricing and capability flags.
    async fn available_models(&self) -> Vec<ModelInfo>;

    /// Send a chat completion request and wait for the full response.
    async fn chat(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> ProviderResult<ChatResponse>;

    /// Send a chat completion request and return a stream of chunks.
    /// The caller consumes the stream incrementally until a `Done`
    /// or `Error` chunk arrives.
    async fn chat_stream(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> ProviderResult<ChatStream>;

    /// Approximate token count for a text string. Implementations
    /// should use the model's tokenizer when available and fall back
    /// to the 4-chars-per-token heuristic otherwise.
    fn count_tokens(&self, text: &str) -> ProviderResult<usize>;

    /// Maximum context window size in tokens for the active model.
    fn max_context_tokens(&self) -> usize;

    /// Lightweight connectivity check. Returns `true` when the
    /// provider is reachable and properly configured.
    async fn health_check(&self) -> ProviderResult<bool>;

    /// Per-million-token pricing for the active model as
    /// `(input_cost, output_cost)` in USD. Returns `(0.0, 0.0)`
    /// when the provider does not expose pricing.
    fn pricing(&self) -> (f64, f64) {
        (0.0, 0.0)
    }

    /// Estimate the USD cost of a request given prompt and completion
    /// token counts. Uses the rates from `pricing()` and does not
    /// account for cache discounts; callers that need precise cost
    /// tracking should use `TokenUsageSnapshot::cost_usd` instead.
    fn estimate_cost(&self, prompt_tokens: usize, completion_tokens: usize) -> f64 {
        let (input_cost, output_cost) = self.pricing();
        (prompt_tokens as f64 / 1_000_000.0) * input_cost
            + (completion_tokens as f64 / 1_000_000.0) * output_cost
    }
}

/// Static information about a model exposed by a provider. The fields
/// are populated from the catalog at provider construction time and
/// do not change during the provider's lifetime.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    /// Model identifier used in API requests (for example `gpt-4o`).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Maximum context window in tokens.
    pub max_context: usize,
    /// Maximum output tokens the model can produce in a single request.
    pub max_output: usize,
    /// Whether the model accepts tool definitions and can produce tool calls.
    pub supports_tools: bool,
    /// Whether the model supports SSE streaming.
    pub supports_streaming: bool,
    /// Whether the model accepts image input alongside text.
    pub supports_vision: bool,
    /// Whether the model has native web search grounding.
    pub supports_web_search: bool,
    /// Cost per 1M input tokens in USD.
    pub input_cost_per_1m: f64,
    /// Cost per 1M output tokens in USD.
    pub output_cost_per_1m: f64,
    /// Cost per 1M cache read tokens in USD, when the provider supports
    /// prompt caching.
    pub cache_read_cost_per_1m: Option<f64>,
    /// Cost per 1M cache write tokens in USD, when the provider charges
    /// for cache population.
    pub cache_write_cost_per_1m: Option<f64>,
    /// Knowledge cutoff date in YYYY-MM-DD format.
    pub knowledge_cutoff: Option<String>,
    /// Model release date in YYYY-MM-DD format.
    pub release_date: Option<String>,
}

impl ModelInfo {
    /// Return `true` when the model exposes at least one cache pricing
    /// field, meaning the provider supports prompt caching for it.
    #[must_use]
    pub fn supports_cache(&self) -> bool {
        self.cache_read_cost_per_1m.is_some() || self.cache_write_cost_per_1m.is_some()
    }
}

/// Configuration for automatic retry with exponential backoff and
/// jitter. Used by the resilient provider wrapper to decide how long
/// to wait between attempts.
#[derive(Debug, Clone)]
pub struct RetryConfig {
    /// Maximum number of retry attempts before giving up.
    pub max_retries: u32,
    /// Base delay applied before the first retry. Subsequent delays
    /// are `base_delay * 2^attempt`.
    pub base_delay: Duration,
    /// Upper bound on the computed delay regardless of the attempt
    /// number.
    pub max_delay: Duration,
    /// Jitter factor in the 0.0–1.0 range. A random fraction of the
    /// computed delay is added to avoid thundering herd effects.
    pub jitter: f64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(30),
            jitter: 0.1,
        }
    }
}

impl RetryConfig {
    /// Compute the delay before a specific retry attempt, including
    /// jitter. The result is always between `base_delay` and
    /// `max_delay`.
    #[must_use]
    pub fn delay_for_attempt(&self, attempt: u32) -> Duration {
        let exp_delay = self
            .base_delay
            .checked_mul(2u32.saturating_pow(attempt))
            .unwrap_or(self.max_delay);
        let capped = exp_delay.min(self.max_delay);

        let jitter_range = capped.as_millis() as f64 * self.jitter;
        let jitter_ms = (rand::random::<f64>() * jitter_range) as u64;
        capped + Duration::from_millis(jitter_ms)
    }
}

impl From<ProviderError> for irvin_core::IrvinError {
    fn from(err: ProviderError) -> Self {
        match err {
            ProviderError::Auth {
                message,
                status_code,
            } => {
                let detail = match status_code {
                    Some(code) => format!("{} (HTTP {})", message, code),
                    None => message,
                };
                irvin_core::IrvinError::config(detail)
            }
            ProviderError::RateLimit { message, .. } => irvin_core::IrvinError::network(message),
            ProviderError::ModelNotFound { message, model } => {
                irvin_core::IrvinError::config(format!("{} (model: {})", message, model))
            }
            ProviderError::ContextLengthExceeded { used, max } => {
                irvin_core::IrvinError::validation(format!(
                    "Context length exceeded: used {} tokens, max {}",
                    used, max
                ))
            }
            ProviderError::Network { message, .. } => irvin_core::IrvinError::network(message),
            ProviderError::InvalidResponse { message } => {
                irvin_core::IrvinError::inference(message)
            }
            ProviderError::ServerError {
                status_code,
                message,
            } => irvin_core::IrvinError::network(format!("HTTP {}: {}", status_code, message)),
            ProviderError::StreamInterrupted { message } => {
                irvin_core::IrvinError::inference(message)
            }
            ProviderError::Config { message } => irvin_core::IrvinError::config(message),
            ProviderError::NotConfigured { provider, message } => {
                irvin_core::IrvinError::config(format!("{}: {}", provider, message))
            }
            ProviderError::Timeout { timeout } => {
                irvin_core::IrvinError::network(format!("Provider timeout after {:?}", timeout))
            }
            ProviderError::ToolError {
                tool_name,
                message,
            } => irvin_core::IrvinError::inference(format!("{}: {}", tool_name, message)),
            ProviderError::Internal(message) => irvin_core::IrvinError::internal(message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn message_system_carries_content_and_role() {
        let msg = Message::system("You are helpful.");
        assert_eq!(msg.role, Role::System);
        assert_eq!(msg.content, "You are helpful.");
        assert!(msg.name.is_none());
        assert!(msg.tool_calls.is_none());
        assert!(msg.tool_call_id.is_none());
    }

    #[test]
    fn message_user_carries_content_and_role() {
        let msg = Message::user("Hello!");
        assert_eq!(msg.role, Role::User);
        assert_eq!(msg.content, "Hello!");
    }

    #[test]
    fn message_assistant_carries_content_and_role() {
        let msg = Message::assistant("Hi there!");
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(msg.content, "Hi there!");
    }

    #[test]
    fn message_tool_result_carries_id_and_content() {
        let msg = Message::tool_result("call_123", "result data");
        assert_eq!(msg.role, Role::Tool);
        assert_eq!(msg.content, "result data");
        assert_eq!(msg.tool_call_id.as_deref(), Some("call_123"));
    }

    #[test]
    fn message_assistant_with_tools_carries_calls() {
        let calls = vec![ToolCall {
            id: "call_1".to_string(),
            name: "search".to_string(),
            arguments: "{}".to_string(),
        }];
        let msg = Message::assistant_with_tools("I will search", calls.clone());
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(msg.content, "I will search");
        assert_eq!(msg.tool_calls.as_ref().unwrap().len(), 1);
        assert_eq!(msg.tool_calls.as_ref().unwrap()[0].name, "search");
    }

    #[test]
    fn message_is_empty_detects_blank_content_and_no_tools() {
        assert!(Message::user("").is_empty());
        assert!(Message::assistant("").is_empty());
        assert!(!Message::user("hello").is_empty());

        let with_empty_tools = Message::assistant_with_tools("", vec![]);
        assert!(with_empty_tools.is_empty());

        let with_tools = Message::assistant_with_tools(
            "",
            vec![ToolCall {
                id: "1".into(),
                name: "x".into(),
                arguments: "{}".into(),
            }],
        );
        assert!(!with_tools.is_empty());
    }

    #[test]
    fn message_estimated_tokens_uses_four_chars_heuristic() {
        let msg = Message::user("Hello, world!");
        let tokens = msg.estimated_tokens();
        assert!(tokens > 0);
        assert!(tokens < 10);
        assert_eq!(tokens, (msg.content.len() + 3) / 4);
    }

    #[test]
    fn message_round_trips_through_json() {
        let msg = Message::assistant_with_tools(
            "Using tools",
            vec![ToolCall {
                id: "call_abc".to_string(),
                name: "get_weather".to_string(),
                arguments: r#"{"city":"Madrid"}"#.to_string(),
            }],
        );
        let json = serde_json::to_string(&msg).expect("serialize");
        let restored: Message = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(msg, restored);
    }

    #[test]
    fn message_serialization_omits_none_fields() {
        let msg = Message::user("hello");
        let json = serde_json::to_string(&msg).expect("serialize");
        assert!(!json.contains("tool_calls"));
        assert!(!json.contains("tool_call_id"));
        assert!(!json.contains("name"));
    }

    #[test]
    fn role_display_matches_serde_rename() {
        assert_eq!(Role::System.to_string(), "system");
        assert_eq!(Role::User.to_string(), "user");
        assert_eq!(Role::Assistant.to_string(), "assistant");
        assert_eq!(Role::Tool.to_string(), "tool");
    }

    #[test]
    fn role_serializes_as_lowercase() {
        let json = serde_json::to_string(&Role::Assistant).expect("serialize");
        assert_eq!(json, r#""assistant""#);
    }

    #[test]
    fn role_deserializes_from_lowercase() {
        let role: Role = serde_json::from_str(r#""system""#).expect("deserialize");
        assert_eq!(role, Role::System);
    }

    #[test]
    fn tool_simple_builds_valid_json_schema() {
        let tool = Tool::simple(
            "read_file",
            "Read a file from disk",
            vec![
                ("path", "string", "File path", true),
                ("encoding", "string", "Text encoding", false),
            ],
        );
        assert_eq!(tool.name, "read_file");
        assert_eq!(tool.description, "Read a file from disk");
        assert!(tool.builtin.is_none());

        let params = tool.parameters.as_object().expect("object schema");
        assert_eq!(params["type"], "object");

        let props = params["properties"].as_object().expect("properties");
        assert!(props.contains_key("path"));
        assert!(props.contains_key("encoding"));
        assert_eq!(props["path"]["type"], "string");
        assert_eq!(props["path"]["description"], "File path");

        let required = params["required"].as_array().expect("required array");
        assert_eq!(required.len(), 1);
        assert_eq!(required[0], "path");
    }

    #[test]
    fn tool_simple_with_no_required_fields_omits_required_key() {
        let tool = Tool::simple(
            "optional_tool",
            "All params optional",
            vec![("hint", "string", "A hint", false)],
        );
        let params = tool.parameters.as_object().expect("object");
        assert!(
            !params.contains_key("required"),
            "required key must be absent when no params are required"
        );
    }

    #[test]
    fn tool_new_preserves_arbitrary_schema() {
        let schema = json!({
            "type": "object",
            "properties": {
                "query": {"type": "string"}
            }
        });
        let tool = Tool::new("search", "Search the web", schema.clone());
        assert_eq!(tool.parameters, schema);
    }

    #[test]
    fn tool_call_parse_arguments_succeeds_for_valid_json() {
        let call = ToolCall {
            id: "call_1".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"city": "Madrid", "units": "celsius"}"#.to_string(),
        };
        let parsed: serde_json::Value = call.parse_arguments().expect("parse");
        assert_eq!(parsed["city"], "Madrid");
        assert_eq!(parsed["units"], "celsius");
    }

    #[test]
    fn tool_call_parse_arguments_fails_for_invalid_json() {
        let call = ToolCall {
            id: "call_1".to_string(),
            name: "broken".to_string(),
            arguments: "not json at all".to_string(),
        };
        assert!(call.parse_arguments::<serde_json::Value>().is_err());
    }

    #[test]
    fn tool_call_parse_arguments_supports_structured_types() {
        #[derive(Deserialize, Debug, PartialEq)]
        struct Args {
            city: String,
            units: String,
        }
        let call = ToolCall {
            id: "call_1".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"city": "Madrid", "units": "celsius"}"#.to_string(),
        };
        let args: Args = call.parse_arguments().expect("parse");
        assert_eq!(
            args,
            Args {
                city: "Madrid".to_string(),
                units: "celsius".to_string(),
            }
        );
    }

    #[test]
    fn chat_options_default_has_sensible_values() {
        let opts = ChatOptions::default();
        assert!((opts.temperature - 0.7).abs() < f32::EPSILON);
        assert!((opts.top_p - 1.0).abs() < f32::EPSILON);
        assert!(opts.max_tokens.is_none());
        assert!(!opts.stream);
        assert!(opts.stop.is_empty());
        assert!(opts.tools.is_empty());
        assert_eq!(opts.tool_choice, ToolChoice::Auto);
        assert!(!opts.enable_web_search);
        assert!(!opts.enable_prompt_caching);
    }

    #[test]
    fn chat_options_deterministic_sets_temperature_to_zero() {
        let opts = ChatOptions::deterministic();
        assert!((opts.temperature - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn chat_options_creative_sets_high_temperature() {
        let opts = ChatOptions::creative();
        assert!((opts.temperature - 1.2).abs() < f32::EPSILON);
    }

    #[test]
    fn chat_options_builder_chain_is_composable() {
        let opts = ChatOptions::default()
            .with_temperature(0.5)
            .with_max_tokens(1000)
            .with_streaming(true)
            .with_prompt_caching(true)
            .with_thinking_budget(4096)
            .with_extra("custom_key", json!("custom_value"));

        assert!((opts.temperature - 0.5).abs() < f32::EPSILON);
        assert_eq!(opts.max_tokens, Some(1000));
        assert!(opts.stream);
        assert!(opts.enable_prompt_caching);
        assert_eq!(opts.thinking_budget_tokens, Some(4096));
        assert_eq!(opts.extra.get("custom_key"), Some(&json!("custom_value")));
    }

    #[test]
    fn chat_options_with_temperature_clamps_to_valid_range() {
        let opts = ChatOptions::default().with_temperature(5.0);
        assert!((opts.temperature - 2.0).abs() < f32::EPSILON);

        let opts = ChatOptions::default().with_temperature(-1.0);
        assert!((opts.temperature - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn chat_options_with_json_response_sets_format() {
        let schema = json!({"type": "object"});
        let opts = ChatOptions::default().with_json_response(Some(schema.clone()), true);
        match &opts.response_format {
            irvin_core::ResponseFormat::Json {
                schema: s,
                strict,
            } => {
                assert_eq!(s.as_ref(), Some(&schema));
                assert!(*strict);
            }
            other => panic!("Expected Json format, got {:?}", other),
        }
    }

    #[test]
    fn chat_options_with_web_search_enables_and_creates_default_config() {
        let opts = ChatOptions::default().with_web_search(true);
        assert!(opts.enable_web_search);
        assert!(opts.web_search.is_some());

        let opts = ChatOptions::default().with_web_search(false);
        assert!(!opts.enable_web_search);
        assert!(opts.web_search.is_none());
    }

    #[test]
    fn chat_options_with_web_search_config_enables_flag() {
        let config = WebSearchConfig {
            max_results: Some(5),
            sources: Some(vec!["example.com".to_string()]),
            location: Some(WebSearchLocation {
                latitude: 40.4,
                longitude: -3.7,
            }),
        };
        let opts = ChatOptions::default().with_web_search_config(config.clone());
        assert!(opts.enable_web_search);
        assert_eq!(opts.web_search, Some(config));
    }

    #[test]
    fn web_search_config_default_has_no_constraints() {
        let config = WebSearchConfig::default();
        assert!(config.max_results.is_none());
        assert!(config.sources.is_none());
        assert!(config.location.is_none());
    }

    #[test]
    fn token_usage_new_derives_total() {
        let usage = TokenUsage::new(100, 50);
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 50);
        assert_eq!(usage.total_tokens, 150);
        assert!(usage.cache_creation_tokens.is_none());
        assert!(usage.cache_read_tokens.is_none());
    }

    #[test]
    fn token_usage_with_cache_attaches_cache_counts() {
        let usage = TokenUsage::new(100, 50).with_cache(Some(20), Some(80));
        assert_eq!(usage.cache_creation_tokens, Some(20));
        assert_eq!(usage.cache_read_tokens, Some(80));
    }

    #[test]
    fn token_usage_has_cache_info_detects_any_cache_field() {
        let plain = TokenUsage::new(100, 50);
        assert!(!plain.has_cache_info());

        let with_read = TokenUsage::new(100, 50).with_cache(None, Some(80));
        assert!(with_read.has_cache_info());

        let with_write = TokenUsage::new(100, 50).with_cache(Some(20), None);
        assert!(with_write.has_cache_info());
    }

    #[test]
    fn token_usage_default_is_zero() {
        let usage = TokenUsage::default();
        assert_eq!(usage.prompt_tokens, 0);
        assert_eq!(usage.completion_tokens, 0);
        assert_eq!(usage.total_tokens, 0);
    }

    #[test]
    fn chat_response_text_returns_message_content() {
        let response = ChatResponse {
            message: Message::assistant("Hello!"),
            usage: TokenUsage::new(10, 5),
            model: "test-model".to_string(),
            finish_reason: Some("stop".to_string()),
            latency: Duration::from_millis(100),
            metadata: HashMap::new(),
            reasoning_content: None,
        };
        assert_eq!(response.text(), "Hello!");
    }

    #[test]
    fn chat_response_has_tool_calls_detects_presence() {
        let plain = ChatResponse {
            message: Message::assistant("No tools"),
            usage: TokenUsage::new(10, 5),
            model: "test".into(),
            finish_reason: None,
            latency: Duration::ZERO,
            metadata: HashMap::new(),
            reasoning_content: None,
        };
        assert!(!plain.has_tool_calls());
        assert!(plain.tool_calls().is_empty());

        let with_tools = ChatResponse {
            message: Message::assistant_with_tools(
                "Using tools",
                vec![ToolCall {
                    id: "1".into(),
                    name: "x".into(),
                    arguments: "{}".into(),
                }],
            ),
            ..plain.clone()
        };
        assert!(with_tools.has_tool_calls());
        assert_eq!(with_tools.tool_calls().len(), 1);
    }

    #[test]
    fn provider_error_is_retryable_classifies_correctly() {
        assert!(ProviderError::RateLimit {
            message: "slow down".into(),
            retry_after: Some(Duration::from_secs(60)),
        }
        .is_retryable());

        assert!(ProviderError::Network {
            message: "timeout".into(),
            retryable: true,
        }
        .is_retryable());

        assert!(!ProviderError::Network {
            message: "dns failure".into(),
            retryable: false,
        }
        .is_retryable());

        assert!(ProviderError::ServerError {
            status_code: 503,
            message: "unavailable".into(),
        }
        .is_retryable());

        assert!(ProviderError::Timeout {
            timeout: Duration::from_secs(30),
        }
        .is_retryable());

        assert!(!ProviderError::Auth {
            message: "bad key".into(),
            status_code: Some(401),
        }
        .is_retryable());

        assert!(!ProviderError::Config {
            message: "bad config".into(),
        }
        .is_retryable());

        assert!(!ProviderError::ModelNotFound {
            model: "gpt-99".into(),
            message: "nope".into(),
        }
        .is_retryable());

        assert!(!ProviderError::ContextLengthExceeded {
            used: 200_000,
            max: 128_000,
        }
        .is_retryable());

        assert!(!ProviderError::InvalidResponse {
            message: "bad json".into(),
        }
        .is_retryable());

        assert!(!ProviderError::Internal("oops".into()).is_retryable());
    }

    #[test]
    fn provider_error_retry_after_only_returns_for_rate_limit() {
        let rl = ProviderError::RateLimit {
            message: "slow".into(),
            retry_after: Some(Duration::from_secs(30)),
        };
        assert_eq!(rl.retry_after(), Some(Duration::from_secs(30)));

        let no_rl = ProviderError::RateLimit {
            message: "slow".into(),
            retry_after: None,
        };
        assert_eq!(no_rl.retry_after(), None);

        let other = ProviderError::Network {
            message: "x".into(),
            retryable: true,
        };
        assert_eq!(other.retry_after(), None);
    }

    #[test]
    fn provider_error_status_code_extracts_http_codes() {
        let auth = ProviderError::Auth {
            message: "bad key".into(),
            status_code: Some(401),
        };
        assert_eq!(auth.status_code(), Some(401));

        let server = ProviderError::ServerError {
            status_code: 503,
            message: "down".into(),
        };
        assert_eq!(server.status_code(), Some(503));

        let network = ProviderError::Network {
            message: "x".into(),
            retryable: true,
        };
        assert_eq!(network.status_code(), None);
    }

    #[test]
    fn provider_error_display_includes_context() {
        let auth = ProviderError::Auth {
            message: "bad key".into(),
            status_code: Some(401),
        };
        let display = auth.to_string();
        assert!(display.contains("401"), "got: {}", display);
        assert!(display.contains("bad key"), "got: {}", display);

        let rl = ProviderError::RateLimit {
            message: "slow".into(),
            retry_after: Some(Duration::from_secs(60)),
        };
        let display = rl.to_string();
        assert!(display.contains("60"), "got: {}", display);
    }

    #[test]
    fn provider_error_to_irvin_error_preserves_status_code_in_message() {
        let auth = ProviderError::Auth {
            message: "invalid key".into(),
            status_code: Some(401),
        };
        let irvin_err: irvin_core::IrvinError = auth.into();
        let display = irvin_err.to_string();
        assert!(
            display.contains("401"),
            "status code must survive conversion, got: {}",
            display
        );

        let server = ProviderError::ServerError {
            status_code: 503,
            message: "down".into(),
        };
        let irvin_err: irvin_core::IrvinError = server.into();
        let display = irvin_err.to_string();
        assert!(
            display.contains("503"),
            "status code must survive conversion, got: {}",
            display
        );
    }

    #[test]
    fn provider_error_to_irvin_error_maps_context_length() {
        let err = ProviderError::ContextLengthExceeded {
            used: 200_000,
            max: 128_000,
        };
        let irvin_err: irvin_core::IrvinError = err.into();
        let display = irvin_err.to_string();
        assert!(
            display.contains("200000") && display.contains("128000"),
            "token counts must survive, got: {}",
            display
        );
    }

    #[test]
    fn provider_error_to_irvin_error_maps_timeout_with_duration() {
        let err = ProviderError::Timeout {
            timeout: Duration::from_secs(30),
        };
        let irvin_err: irvin_core::IrvinError = err.into();
        let display = irvin_err.to_string();
        assert!(
            display.contains("30"),
            "timeout duration must survive, got: {}",
            display
        );
    }

    #[test]
    fn provider_error_to_irvin_error_maps_model_not_found_with_model_name() {
        let err = ProviderError::ModelNotFound {
            model: "gpt-99".into(),
            message: "does not exist".into(),
        };
        let irvin_err: irvin_core::IrvinError = err.into();
        let display = irvin_err.to_string();
        assert!(
            display.contains("gpt-99"),
            "model name must survive, got: {}",
            display
        );
    }

    #[test]
    fn provider_error_to_irvin_error_maps_tool_error_with_tool_name() {
        let err = ProviderError::ToolError {
            tool_name: "search".into(),
            message: "query too long".into(),
        };
        let irvin_err: irvin_core::IrvinError = err.into();
        let display = irvin_err.to_string();
        assert!(
            display.contains("search"),
            "tool name must survive, got: {}",
            display
        );
    }

    #[test]
    fn retry_config_delay_grows_exponentially() {
        let config = RetryConfig {
            max_retries: 5,
            base_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(10),
            jitter: 0.0,
        };
        assert_eq!(config.delay_for_attempt(0), Duration::from_millis(100));
        assert_eq!(config.delay_for_attempt(1), Duration::from_millis(200));
        assert_eq!(config.delay_for_attempt(2), Duration::from_millis(400));
        assert_eq!(config.delay_for_attempt(3), Duration::from_millis(800));
    }

    #[test]
    fn retry_config_delay_caps_at_max_delay() {
        let config = RetryConfig {
            max_retries: 20,
            base_delay: Duration::from_secs(1),
            max_delay: Duration::from_secs(5),
            jitter: 0.0,
        };
        assert_eq!(config.delay_for_attempt(10), Duration::from_secs(5));
        assert_eq!(config.delay_for_attempt(20), Duration::from_secs(5));
    }

    #[test]
    fn retry_config_jitter_stays_within_bounds() {
        let config = RetryConfig {
            max_retries: 3,
            base_delay: Duration::from_millis(1000),
            max_delay: Duration::from_secs(10),
            jitter: 0.5,
        };
        for _ in 0..100 {
            let delay = config.delay_for_attempt(0);
            assert!(
                delay >= Duration::from_millis(1000),
                "delay must be at least base_delay, got {:?}",
                delay
            );
            assert!(
                delay <= Duration::from_millis(1500),
                "delay must be at most base_delay + 50% jitter, got {:?}",
                delay
            );
        }
    }

    #[test]
    fn retry_config_default_matches_expected_values() {
        let config = RetryConfig::default();
        assert_eq!(config.max_retries, 3);
        assert_eq!(config.base_delay, Duration::from_millis(500));
        assert_eq!(config.max_delay, Duration::from_secs(30));
        assert!((config.jitter - 0.1).abs() < f64::EPSILON);
    }

    #[test]
    fn cost_estimation_uses_million_token_rates() {
        let input_cost = 5.0;
        let output_cost = 15.0;
        let prompt_tokens = 1000;
        let completion_tokens = 500;

        let cost = (prompt_tokens as f64 / 1_000_000.0) * input_cost
            + (completion_tokens as f64 / 1_000_000.0) * output_cost;

        assert!((cost - 0.0125).abs() < 0.001);
    }

    #[test]
    fn model_info_supports_cache_detects_cache_pricing() {
        let with_cache = ModelInfo {
            id: "claude-3.5-sonnet".into(),
            name: "Claude 3.5 Sonnet".into(),
            max_context: 200_000,
            max_output: 8_192,
            supports_tools: true,
            supports_streaming: true,
            supports_vision: true,
            supports_web_search: false,
            input_cost_per_1m: 3.0,
            output_cost_per_1m: 15.0,
            cache_read_cost_per_1m: Some(0.3),
            cache_write_cost_per_1m: Some(3.75),
            knowledge_cutoff: None,
            release_date: None,
        };
        assert!(with_cache.supports_cache());

        let without_cache = ModelInfo {
            cache_read_cost_per_1m: None,
            cache_write_cost_per_1m: None,
            ..with_cache.clone()
        };
        assert!(!without_cache.supports_cache());

        let read_only = ModelInfo {
            cache_read_cost_per_1m: Some(0.5),
            cache_write_cost_per_1m: None,
            ..with_cache
        };
        assert!(read_only.supports_cache());
    }

    #[test]
    fn tool_choice_default_is_auto() {
        assert_eq!(ToolChoice::default(), ToolChoice::Auto);
    }

    #[test]
    fn tool_choice_serializes_as_snake_case() {
        let auto = serde_json::to_string(&ToolChoice::Auto).expect("serialize");
        assert_eq!(auto, r#""auto""#);

        let none = serde_json::to_string(&ToolChoice::None).expect("serialize");
        assert_eq!(none, r#""none""#);

        let required = serde_json::to_string(&ToolChoice::Required("search".into()))
            .expect("serialize");
        assert!(required.contains("required"));
        assert!(required.contains("search"));
    }

    #[test]
    fn stream_chunk_variants_are_distinguishable() {
        let content = StreamChunk::Content("hello".into());
        let reasoning = StreamChunk::Reasoning("thinking".into());
        let tool_call = StreamChunk::ToolCall(ToolCallDelta {
            index: 0,
            id: Some("1".into()),
            name: Some("search".into()),
            arguments_delta: Some("{}".into()),
        });
        let done = StreamChunk::Done {
            usage: Some(TokenUsage::new(10, 5)),
            finish_reason: Some("stop".into()),
        };
        let error = StreamChunk::Error(ProviderError::Internal("oops".into()));

        assert!(matches!(content, StreamChunk::Content(_)));
        assert!(matches!(reasoning, StreamChunk::Reasoning(_)));
        assert!(matches!(tool_call, StreamChunk::ToolCall(_)));
        assert!(matches!(done, StreamChunk::Done { .. }));
        assert!(matches!(error, StreamChunk::Error(_)));
    }

    #[test]
    fn tool_call_delta_carries_partial_information() {
        let delta = ToolCallDelta {
            index: 0,
            id: None,
            name: None,
            arguments_delta: Some(r#"{"ci"#.into()),
        };
        assert!(delta.id.is_none());
        assert!(delta.name.is_none());
        assert!(delta.arguments_delta.is_some());
    }

    #[test]
    fn builtin_tool_variants_are_distinct() {
        let ws = BuiltinTool::WebSearch(WebSearchConfig::default());
        let fs = BuiltinTool::FileSearch;
        let ci = BuiltinTool::CodeInterpreter;
        let cu = BuiltinTool::ComputerUse;

        assert!(matches!(ws, BuiltinTool::WebSearch(_)));
        assert!(matches!(fs, BuiltinTool::FileSearch));
        assert!(matches!(ci, BuiltinTool::CodeInterpreter));
        assert!(matches!(cu, BuiltinTool::ComputerUse));

        assert_ne!(
            serde_json::to_string(&fs).unwrap(),
            serde_json::to_string(&ci).unwrap()
        );
    }

    #[test]
    fn web_search_location_round_trips_through_json() {
        let loc = WebSearchLocation {
            latitude: 40.4168,
            longitude: -3.7038,
        };
        let json = serde_json::to_string(&loc).expect("serialize");
        let restored: WebSearchLocation = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(loc, restored);
    }

    #[test]
    fn provider_error_is_clone_safe() {
        let original = ProviderError::RateLimit {
            message: "slow down".into(),
            retry_after: Some(Duration::from_secs(30)),
        };
        let cloned = original.clone();
        assert_eq!(original.to_string(), cloned.to_string());
        assert_eq!(original.is_retryable(), cloned.is_retryable());
    }

    #[test]
    fn message_equality_works_for_identical_messages() {
        let a = Message::user("hello");
        let b = Message::user("hello");
        assert_eq!(a, b);

        let c = Message::user("world");
        assert_ne!(a, c);
    }
}
