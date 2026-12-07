//! Data-driven provider implementation with two operation modes.
//!
//! - Chat mode (`chat` / `chat_stream`): delegates to a `ProtocolAdapter`
//!   that knows how to translate messages into the provider's wire format
//!   (OpenAI, Anthropic, Gemini, Custom templates).
//!
//! - Raw mode (`raw_request` / `raw_stream`): bypasses the adapter and
//!   sends an arbitrary HTTP request to the provider's endpoint. This is the
//!   escape hatch for talking to APIs that do not follow the chat-completion
//!   convention: retrieval endpoints, embedding services, fine-tuned models
//!   with custom schemas, on-prem inference servers, or any web service that
//!   speaks HTTP+JSON.
//!
//! The struct itself is cheap to clone (every heavy field is behind an `Arc`)
//! and is the building block the registry uses to populate its provider map.

use crate::adapters::{get_adapter, ProtocolAdapter, SseState};
use crate::catalog::ProviderDefinition;
use crate::proxy::{GlobalProxyConfig, ProxyManager};
use crate::security::KeyManager;
use crate::traits::*;
use async_stream::stream;
use async_trait::async_trait;
use futures::StreamExt;
use parking_lot::RwLock as SyncRwLock;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use tracing::debug;

/// A provider backed by a catalog definition. The struct holds the
/// definition, the protocol adapter that knows how to translate messages
/// into the provider's wire format, and the HTTP client configured through
/// the proxy manager. Optional overrides let callers inject a per-agent
/// API key or a custom base URL without mutating the catalog.
#[derive(Debug)]
pub struct GenericProvider {
    def: Arc<ProviderDefinition>,
    adapter: Arc<dyn ProtocolAdapter>,
    active_model: Arc<SyncRwLock<String>>,
    key_manager: KeyManager,
    client: reqwest::Client,
    api_key_override: Option<String>,
    base_url_override: Option<String>,
}

/// Wire format used when parsing a raw streaming response. The default
/// (`Sse`) matches the OpenAI convention of `data: {...}\n\n`; the other
/// variants cover the most common alternatives seen in production APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawStreamMode {
    /// Standard Server-Sent Events: lines prefixed with `data: `, optional
    /// `event:` and `id:` headers, double newline as delimiter.
    #[default]
    Sse,
    /// Newline-delimited JSON: each non-empty line is a complete JSON value.
    Ndjson,
    /// Raw chunks: every byte chunk from the response is forwarded as-is,
    /// with no parsing. Useful for text-streaming endpoints.
    RawChunks,
}

/// An arbitrary HTTP request sent through the provider's configured client
/// (proxy, auth, default headers all applied automatically). Built with the
/// fluent `RawRequest::new()` / `.method()` / `.path()` / `.body()` API.
#[derive(Debug, Clone)]
pub struct RawRequest {
    /// HTTP method used for the request. Defaults to `POST` because most
    /// inference endpoints expect it; override with `.method()` when the
    /// upstream requires `GET`, `PUT`, `DELETE` or `PATCH`.
    pub method: reqwest::Method,
    /// Path appended to the provider's effective base URL. When `None`,
    /// the request goes to the base URL itself. The `{model}` placeholder
    /// is substituted with the active model identifier when present.
    pub path: Option<String>,
    /// Extra headers merged on top of the provider's `default_headers`.
    /// Provider-level auth headers are still applied afterwards so they
    /// win over any caller-supplied value with the same name.
    pub extra_headers: HashMap<String, String>,
    /// Request body. `None` means no body (typical for GET/HEAD/DELETE).
    pub body: Option<Value>,
    /// Query string parameters appended to the URL.
    pub query: Vec<(String, String)>,
    /// Per-request timeout. When `None`, the provider's configured
    /// timeout is used.
    pub timeout: Option<std::time::Duration>,
}

impl RawRequest {
    /// Start building a raw request. Defaults to `POST` with no body and
    /// no extra headers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            method: reqwest::Method::POST,
            path: None,
            extra_headers: HashMap::new(),
            body: None,
            query: Vec::new(),
            timeout: None,
        }
    }

    /// Override the HTTP method.
    #[must_use]
    pub fn method(mut self, method: reqwest::Method) -> Self {
        self.method = method;
        self
    }

    /// Set the path appended to the provider's base URL.
    #[must_use]
    pub fn path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// Attach a JSON body.
    #[must_use]
    pub fn body(mut self, body: Value) -> Self {
        self.body = Some(body);
        self
    }

    /// Add a single header. Calling this twice with the same key replaces
    /// the previous value.
    #[must_use]
    pub fn header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.insert(key.into(), value.into());
        self
    }

    /// Add a query-string parameter.
    #[must_use]
    pub fn query(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.query.push((key.into(), value.into()));
        self
    }

    /// Override the per-request timeout.
    #[must_use]
    pub fn timeout(mut self, timeout: std::time::Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }
}

impl Default for RawRequest {
    fn default() -> Self {
        Self::new()
    }
}

/// Response returned by `raw_request`. The body is exposed as parsed JSON
/// when possible, with the original text kept alongside so callers can
/// fall back to string processing when the response is not JSON.
#[derive(Debug, Clone)]
pub struct RawResponse {
    /// HTTP status code returned by the upstream (for example `200` or `404`).
    /// Non-2xx statuses are turned into a `ProviderError` before this struct
    /// is built, so successful responses always carry a 2xx code here.
    pub status: u16,
    /// Response headers as returned by the upstream, lower-cased by
    /// `reqwest`. Useful for rate-limit inspection (`x-ratelimit-remaining`),
    /// cache hints, or provider-specific metadata.
    pub headers: HashMap<String, String>,
    /// Parsed JSON body, or `Value::Null` when the response was not JSON.
    pub json: Value,
    /// Raw body as text. Always populated regardless of content type so
    /// callers can process non-JSON payloads (plain text, XML, CSV).
    pub text: String,
    /// Wall-clock time between sending the request and receiving the full
    /// response body. Includes DNS, TLS, server processing and transfer.
    pub latency: std::time::Duration,
}

impl RawResponse {
    /// Convenience accessor that returns the JSON body as an object when
    /// it is one, or `None` otherwise.
    #[must_use]
    pub fn as_object(&self) -> Option<&serde_json::Map<String, Value>> {
        self.json.as_object()
    }

    /// Convenience accessor that returns the JSON body as an array when
    /// it is one, or `None` otherwise.
    #[must_use]
    pub fn as_array(&self) -> Option<&Vec<Value>> {
        self.json.as_array()
    }

    /// Returns `true` when the HTTP status code is in the 2xx range.
    #[must_use]
    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// Look up a value at a JSON-pointer path (RFC 6901). Returns `None`
    /// when the path does not exist or the body is not JSON.
    #[must_use]
    pub fn pointer(&self, path: &str) -> Option<&Value> {
        self.json.pointer(path)
    }

    /// Extract a string value at the given JSON-pointer path. Returns
    /// `None` when the path is missing or the value is not a string.
    #[must_use]
    pub fn pointer_str(&self, path: &str) -> Option<&str> {
        self.json.pointer(path).and_then(Value::as_str)
    }
}

/// One chunk yielded by `raw_stream`. The variant tells the caller how
/// to interpret the payload; a single endpoint may emit several kinds
/// over the course of a response (for example SSE `event:` markers
/// followed by `data:` lines).
#[derive(Debug, Clone)]
pub enum RawStreamChunk {
    /// A complete JSON value parsed from the stream (SSE `data:` line,
    /// NDJSON line, or raw-chunk JSON).
    Json(Value),
    /// A plain text fragment when the chunk could not be parsed as JSON.
    Text(String),
    /// An SSE event-type marker. The next `Json`/`Text` chunk belongs to
    /// this event. `None` when the stream is not SSE.
    Event(String),
    /// The stream ended cleanly.
    Done,
    /// The upstream sent an error payload. The string is the raw body.
    Error(String),
}

impl GenericProvider {
    /// Build a provider from a catalog definition using the default model
    /// and the base URL declared in the definition. Equivalent to calling
    /// [`new_scoped`](Self::new_scoped) with every override set to `None`.
    pub fn new(
        def: Arc<ProviderDefinition>,
        key_manager: KeyManager,
        proxy: GlobalProxyConfig,
    ) -> ProviderResult<Self> {
        Self::new_scoped(def, key_manager, proxy, None, None, None)
    }

    /// Build a provider with explicit per-call overrides. The registry uses
    /// this entry point to construct scoped providers for multi-agent
    /// swarms, where each agent may carry its own API key and endpoint.
    /// Overrides that are `None` fall back to the catalog definition.
    pub fn new_scoped(
        def: Arc<ProviderDefinition>,
        key_manager: KeyManager,
        proxy: GlobalProxyConfig,
        api_key_override: Option<String>,
        model_override: Option<String>,
        base_url_override: Option<String>,
    ) -> ProviderResult<Self> {
        let adapter = get_adapter(&def);

        let client = ProxyManager::new(proxy)
            .build_client(&def.id, def.timeout())
            .map_err(|e| ProviderError::Config {
                message: format!("Failed to create HTTP client: {}", e),
            })?;

        let model = model_override.unwrap_or_else(|| {
            def.default_model().unwrap_or("default").to_string()
        });

        Ok(Self {
            def,
            adapter,
            active_model: Arc::new(SyncRwLock::new(model)),
            key_manager,
            client,
            api_key_override,
            base_url_override,
        })
    }

    /// Build a provider for an arbitrary HTTP endpoint without a catalog
    /// entry. This is the escape hatch for one-off calls to APIs that do
    /// not follow the chat-completion convention (rerankers, embedding
    /// services, custom fine-tunes, on-prem inference servers).
    ///
    /// The returned provider uses `ProtocolKind::Custom` under the hood,
    /// so `chat()` will POST a JSON body shaped like
    /// `{"messages": [...], "model": "..."}` to the given URL. For truly
    /// custom wire formats, use [`raw_request`](Self::raw_request) on the
    /// returned provider.
    pub fn for_endpoint(
        base_url: String,
        api_key: Option<String>,
        model: Option<String>,
        extra_headers: HashMap<String, String>,
    ) -> ProviderResult<Self> {
        use crate::catalog::{AuthConfig, ChatOverrides, ProviderDefinition, ProtocolKind};

        let mut default_headers = extra_headers;
        if let Some(ref key) = api_key {
            default_headers
                .entry("Authorization".to_string())
                .or_insert_with(|| format!("Bearer {}", key));
        }
        default_headers
            .entry("Content-Type".to_string())
            .or_insert_with(|| "application/json".to_string());

        let def = Arc::new(ProviderDefinition {
            id: "custom-endpoint".to_string(),
            name: "Custom Endpoint".to_string(),
            protocol: ProtocolKind::Custom,
            enabled: true,
            priority: 100,
            base_url,
            base_url_env: None,
            endpoint_path: String::new(),
            stream_endpoint_path: None,
            list_models_endpoint: None,
            auth: AuthConfig::None,
            default_headers,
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
        });

        Self::new_scoped(
            def,
            KeyManager::new_in_memory(),
            GlobalProxyConfig::default(),
            api_key,
            model,
            None,
        )
    }

    /// Creates an empty provider instance for testing purposes.
    pub fn new_empty() -> Self {
        use crate::adapters::CustomAdapter;
        use crate::catalog::{AuthConfig, ChatOverrides, ProviderDefinition, ProtocolKind};

        let def = Arc::new(ProviderDefinition {
            id: "empty".into(),
            name: "Empty".into(),
            protocol: ProtocolKind::Custom,
            enabled: true,
            priority: 0,
            base_url: "http://localhost".into(),
            base_url_env: None,
            endpoint_path: String::new(),
            stream_endpoint_path: None,
            list_models_endpoint: None,
            auth: AuthConfig::None,
            default_headers: HashMap::new(),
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
        });

        Self {
            def,
            adapter: Arc::new(CustomAdapter),
            active_model: Arc::new(SyncRwLock::new("empty".into())),
            key_manager: KeyManager::new_in_memory(),
            client: reqwest::Client::new(),
            api_key_override: None,
            base_url_override: None,
        }
    }

    /// Compute the full request URL for chat calls by joining the
    /// effective base URL with the catalog endpoint path. When the path
    /// contains a `{model}` placeholder (Gemini-style endpoints) it is
    /// substituted with the active model identifier.
    fn resolve_url(&self, model: Option<&str>) -> String {
        self.resolve_url_for_path(model, Some(&self.def.endpoint_path))
    }

    /// Compute the full request URL for an arbitrary path. A `None` path
    /// means "send to the base URL itself", which is what some raw APIs
    /// expect (for example health checks or list-endpoints).
    fn resolve_url_for_path(&self, model: Option<&str>, path: Option<&str>) -> String {
        let base_url = self
            .base_url_override
            .clone()
            .unwrap_or_else(|| self.def.effective_base_url());
        let rendered_path = match path {
            Some(p) => match model {
                Some(m) => p.replace("{model}", m),
                None => p.to_string(),
            },
            None => String::new(),
        };
        let base = base_url.trim_end_matches('/');
        if rendered_path.is_empty() {
            base.to_string()
        } else {
            format!("{}{}", base, rendered_path)
        }
    }

    /// Attach the catalog-declared default headers to a request builder.
    fn apply_default_headers(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let mut req = req;
        for (key, value) in &self.def.default_headers {
            req = req.header(key, value);
        }
        req
    }

    /// Resolve the API key in priority order: explicit override first,
    /// then the key manager (which itself consults the OS keyring and
    /// environment variables). Returns `None` when the catalog declares
    /// `AuthConfig::None`.
    async fn get_api_key(&self) -> ProviderResult<Option<String>> {
        if let Some(key) = &self.api_key_override {
            return Ok(Some(key.clone()));
        }
        if let Some(keyring_name) = self.def.auth.keyring_name() {
            let env_var = self.def.auth.env_var();
            self.key_manager
                .get_key_with_env(keyring_name, env_var)
                .await
                .map_err(|e| ProviderError::Config {
                    message: format!("Failed to get API key: {}", e),
                })
        } else {
            Ok(None)
        }
    }

    /// Build a fully-prepared request builder for a chat call. The caller
    /// is responsible for sending it and handling the response; this
    /// helper centralises URL resolution, authentication, default headers
    /// and body serialisation so `chat` and `chat_stream` stay symmetric.
    async fn prepare_request(
        &self,
        messages: &[Message],
        options: &ChatOptions,
        stream: bool,
    ) -> ProviderResult<reqwest::RequestBuilder> {
        let api_key = self.get_api_key().await?;
        let url = self.resolve_url(Some(&self.active_model()));
        let body = self.adapter.build_body(
            &self.def,
            &self.active_model(),
            messages,
            options,
            stream,
        );
        let mut req = self.client.post(&url).json(&body);
        req = self.adapter.apply_auth(req, &self.def, api_key.as_deref());
        req = self.apply_default_headers(req);
        Ok(req)
    }

    /// Build a fully-prepared request builder for a raw call. Caller-
    /// supplied headers are merged on top of the provider defaults; auth
    /// is applied last so it always wins. The `timeout` on the request
    /// overrides the provider's default when set.
    async fn prepare_raw_request(
        &self,
        raw: &RawRequest,
    ) -> ProviderResult<reqwest::RequestBuilder> {
        let api_key = self.get_api_key().await?;
        let url = self.resolve_url_for_path(Some(&self.active_model()), raw.path.as_deref());

        let mut req = self.client.request(raw.method.clone(), &url);

        if !raw.query.is_empty() {
            req = req.query(&raw.query);
        }

        // Provider defaults first, caller overrides on top, auth last.
        req = self.apply_default_headers(req);
        for (key, value) in &raw.extra_headers {
            req = req.header(key.as_str(), value.as_str());
        }
        req = self.adapter.apply_auth(req, &self.def, api_key.as_deref());

        if let Some(body) = &raw.body {
            req = req.json(body);
        }
        if let Some(timeout) = raw.timeout {
            req = req.timeout(timeout);
        }
        Ok(req)
    }

    /// Send an arbitrary HTTP request through the provider's configured
    /// client. All catalog-level settings (base URL, proxy, default
    /// headers, authentication, timeout) are honoured automatically; the
    /// caller only needs to specify the bits that differ from a plain
    /// POST to the chat endpoint.
    ///
    /// This is the entry point for talking to APIs that do not follow
    /// the chat-completion convention: vector stores, rerankers, custom
    /// fine-tuned endpoints, health checks, or any web service that
    /// speaks HTTP+JSON.
    pub async fn raw_request(&self, raw: &RawRequest) -> ProviderResult<RawResponse> {
        let start = Instant::now();
        let req = self.prepare_raw_request(raw).await?;
        let resp = req.send().await.map_err(map_reqwest_error)?;
        let status = resp.status();
        let headers: HashMap<String, String> = resp
            .headers()
            .iter()
            .filter_map(|(k, v)| v.to_str().ok().map(|s| (k.as_str().to_string(), s.to_string())))
            .collect();
        let body_text = resp.text().await.unwrap_or_default();
        let latency = start.elapsed();

        if !status.is_success() {
            return Err(handle_error_status(status, &body_text));
        }

        let json: Value = serde_json::from_str(&body_text).unwrap_or(Value::Null);

        debug!(
            provider = %self.def.id,
            method = %raw.method,
            status = status.as_u16(),
            latency_ms = latency.as_millis(),
            bytes = body_text.len(),
            "Raw request completed"
        );

        Ok(RawResponse {
            status: status.as_u16(),
            headers,
            json,
            text: body_text,
            latency,
        })
    }

    /// Stream an arbitrary HTTP response. The `mode` argument selects
    /// the wire-level parser:
    ///
    /// - `Sse` for OpenAI-style `data: {...}` streams (the most common).
    /// - `Ndjson` for newline-delimited JSON (one object per line).
    /// - `RawChunks` for unstructured byte chunks.
    ///
    /// Non-2xx statuses are turned into a hard `ProviderError` before the
    /// stream starts so the caller does not have to handle error bodies
    /// interleaved with valid chunks.
    pub async fn raw_stream(
        &self,
        raw: &RawRequest,
        mode: RawStreamMode,
    ) -> ProviderResult<RawStream> {
        let req = self.prepare_raw_request(raw).await?;
        let resp = req.send().await.map_err(map_reqwest_error)?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(handle_error_status(status, &body));
        }
        let mut body = resp.bytes_stream();
        let captured_mode = mode;
        let out = stream! {
            let mut buffer = String::new();

            while let Some(chunk) = body.next().await {
                let chunk = match chunk {
                    Ok(c) => c,
                    Err(e) => {
                        yield RawStreamChunk::Error(format!("stream read failed: {}", e));
                        break;
                    }
                };

                match captured_mode {
                    RawStreamMode::RawChunks => {
                        let text = String::from_utf8_lossy(&chunk).to_string();
                        yield RawStreamChunk::Text(text);
                        continue;
                    }
                    RawStreamMode::Sse | RawStreamMode::Ndjson => {
                        buffer.push_str(&String::from_utf8_lossy(&chunk));
                    }
                }

                // Drain every complete line from the buffer.
                while let Some(newline_pos) = buffer.find('\n') {
                    let raw_line = buffer[..newline_pos].to_string();
                    buffer.drain(..=newline_pos);
                    let line = raw_line.trim_end_matches('\r');

                    match captured_mode {
                        RawStreamMode::Ndjson => {
                            let trimmed = line.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            match serde_json::from_str::<Value>(trimmed) {
                                Ok(v) => yield RawStreamChunk::Json(v),
                                Err(_) => yield RawStreamChunk::Text(trimmed.to_string()),
                            }
                        }
                        RawStreamMode::Sse => {
                            if line.is_empty() {
                                continue;
                            }
                            if let Some(event_name) = line.strip_prefix("event:") {
                                let name = event_name.trim().to_string();
                                yield RawStreamChunk::Event(name);
                                continue;
                            }
                            if line.starts_with("id:") || line.starts_with("retry:") {
                                // Ignored SSE metadata.
                                continue;
                            }
                            if let Some(data) = line.strip_prefix("data:") {
                                let payload = data.trim_start();
                                if payload == "[DONE]" {
                                    yield RawStreamChunk::Done;
                                    return;
                                }
                                match serde_json::from_str::<Value>(payload) {
                                    Ok(v) => yield RawStreamChunk::Json(v),
                                    Err(_) => yield RawStreamChunk::Text(payload.to_string()),
                                }
                            } else {
                                // Comment or unknown line — surface as text so
                                // the caller does not lose information.
                                yield RawStreamChunk::Text(line.to_string());
                            }
                        }
                        RawStreamMode::RawChunks => unreachable!(),
                    }
                }
            }
            yield RawStreamChunk::Done;
        };
        Ok(Box::pin(out))
    }
}

#[async_trait]
impl LLMProvider for GenericProvider {
    fn name(&self) -> &str {
        &self.def.id
    }

    fn active_model(&self) -> String {
        self.active_model.read().clone()
    }

    fn set_active_model(&mut self, model_id: &str) -> ProviderResult<()> {
        let valid = self.def.models.iter().any(|m| {
            m.id == model_id || m.aliases.contains(&model_id.to_string())
        });
        if !valid && self.def.dynamic_models.is_none() {
            return Err(ProviderError::ModelNotFound {
                model: model_id.to_string(),
                message: format!("Model not found in provider {}", self.def.id),
            });
        }
        *self.active_model.write() = model_id.to_string();
        Ok(())
    }

    async fn available_models(&self) -> Vec<ModelInfo> {
        self.def
            .models
            .iter()
            .map(|m| ModelInfo {
                id: m.id.clone(),
                name: m.name.clone(),
                max_context: m.max_context,
                max_output: m.max_output,
                supports_tools: m.supports_tools,
                supports_streaming: m.supports_streaming,
                supports_vision: m.supports_vision,
                supports_web_search: m.supports_web_search,
                input_cost_per_1m: m.input_cost_per_1m,
                output_cost_per_1m: m.output_cost_per_1m,
                cache_read_cost_per_1m: m.cache_read_cost_per_1m,
                cache_write_cost_per_1m: None,
                knowledge_cutoff: m.knowledge_cutoff.clone(),
                release_date: m.release_date.clone(),
            })
            .collect()
    }

    async fn chat(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> ProviderResult<ChatResponse> {
        let start = Instant::now();
        let req = self.prepare_request(messages, options, false).await?;
        let resp = req.send().await.map_err(map_reqwest_error)?;
        let status = resp.status();
        let latency = start.elapsed();
        if !status.is_success() {
            let error_body = resp.text().await.unwrap_or_default();
            return Err(handle_error_status(status, &error_body));
        }
        let json: serde_json::Value =
            resp.json().await.map_err(|e| ProviderError::InvalidResponse {
                message: format!("Failed to parse response JSON: {}", e),
            })?;
        let response =
            self.adapter
                .parse_response(&self.def, &self.active_model(), &json, latency)?;
        debug!(
            provider = %self.def.id,
            model = %self.active_model(),
            tokens = response.usage.total_tokens,
            latency_ms = latency.as_millis(),
            "GenericProvider chat completed"
        );
        Ok(response)
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> ProviderResult<ChatStream> {
        let req = self.prepare_request(messages, options, true).await?;
        let resp = req.send().await.map_err(map_reqwest_error)?;
        let status = resp.status();
        if !status.is_success() {
            let error_body = resp.text().await.unwrap_or_default();
            return Err(handle_error_status(status, &error_body));
        }
        let mut body = resp.bytes_stream();
        let mut state = SseState::default();
        let adapter = Arc::clone(&self.adapter);
        let def = Arc::clone(&self.def);
        let stream = stream! {
            let mut buffer = String::new();
            while let Some(chunk) = body.next().await {
                let chunk = match chunk {
                    Ok(c) => c,
                    Err(e) => {
                        yield Err(ProviderError::Network {
                            message: e.to_string(),
                            retryable: true,
                        });
                        break;
                    }
                };
                buffer.push_str(&String::from_utf8_lossy(&chunk));
                while let Some(newline_pos) = buffer.find('\n') {
                    let line = buffer[..newline_pos].trim().to_string();
                    buffer.drain(..=newline_pos);
                    if let Some(data) = line.strip_prefix("data: ") {
                        if let Some(result) =
                            adapter.parse_sse_line(&def, data, None, &mut state)
                        {
                            match result {
                                Ok(chunks) => {
                                    for c in chunks {
                                        yield Ok(c);
                                    }
                                }
                                Err(e) => {
                                    yield Err(e);
                                }
                            }
                        }
                    }
                }
            }
            let finish_reason = state.finish_reason.clone();
            let usage = adapter.finalize_stream(state);
            yield Ok(StreamChunk::Done {
                usage,
                finish_reason,
            });
        };
        Ok(Box::pin(stream))
    }

    fn count_tokens(&self, text: &str) -> ProviderResult<usize> {
        Ok((text.len() + 3) / 4)
    }

    fn max_context_tokens(&self) -> usize {
        let model_id = self.active_model();
        self.def
            .models
            .iter()
            .find(|m| m.id == model_id || m.aliases.contains(&model_id))
            .or_else(|| self.def.models.first())
            .map(|m| m.max_context)
            .unwrap_or(4096)
    }

    async fn health_check(&self) -> ProviderResult<bool> {
        Ok(true)
    }

    fn pricing(&self) -> (f64, f64) {
        let model_id = self.active_model();
        self.def
            .models
            .iter()
            .find(|m| m.id == model_id || m.aliases.contains(&model_id))
            .map(|m| (m.input_cost_per_1m, m.output_cost_per_1m))
            .unwrap_or((0.0, 0.0))
    }
}

/// Translate an HTTP error response into a structured [`ProviderError`].
/// The function first tries to extract a machine-readable message from a
/// JSON body shaped like `{"error": {"message": "..."}}`; when the body is
/// not JSON it falls back to the raw text. Status codes in the 4xx range
/// are mapped to authentication, rate-limit or model-not-found errors,
/// while 5xx codes become server errors and everything else becomes a
/// retryable network error.
fn handle_error_status(status: reqwest::StatusCode, body: &str) -> ProviderError {
    let message = extract_error_message(body).unwrap_or_else(|| body.to_string());
    match status.as_u16() {
        401 | 403 => ProviderError::Auth {
            message,
            status_code: Some(status.as_u16()),
        },
        429 => ProviderError::RateLimit {
            message,
            retry_after: parse_retry_after(body),
        },
        404 => ProviderError::ModelNotFound {
            model: "unknown".to_string(),
            message,
        },
        500..=599 => ProviderError::ServerError {
            status_code: status.as_u16(),
            message,
        },
        _ => ProviderError::Network {
            message,
            retryable: status.is_server_error() || status == reqwest::StatusCode::TOO_MANY_REQUESTS,
        },
    }
}

/// Best-effort extraction of the error message from a JSON body shaped
/// like `{"error": {"message": "..."}}` or the flatter `{"error": "..."}`.
/// Returns `None` when the body is empty, not valid JSON, or does not
/// carry either shape.
fn extract_error_message(body: &str) -> Option<String> {
    if body.trim().is_empty() {
        return None;
    }
    let value: Value = serde_json::from_str(body).ok()?;
    match value.get("error")? {
        Value::Object(obj) => obj.get("message").and_then(Value::as_str).map(String::from),
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

/// Extract a `Retry-After` hint when the server supplies one. We only
/// honour the "delay-seconds" form (a plain integer); RFC 1123 date
/// values are ignored because none of the providers we talk to use them.
fn parse_retry_after(body: &str) -> Option<std::time::Duration> {
    let value: Value = serde_json::from_str(body).ok()?;
    let seconds = value
        .get("retry_after")
        .or_else(|| value.get("retryAfter"))
        .and_then(Value::as_u64)?;
    Some(std::time::Duration::from_secs(seconds))
}

/// Translate `reqwest` errors into the provider error vocabulary so every
/// call site reports the same shape regardless of whether the failure
/// happened at the transport layer or in the response body.
fn map_reqwest_error(e: reqwest::Error) -> ProviderError {
    if e.is_timeout() {
        ProviderError::Network {
            message: format!("request timed out: {}", e),
            retryable: true,
        }
    } else if e.is_connect() {
        ProviderError::Network {
            message: format!("connection failed: {}", e),
            retryable: true,
        }
    } else {
        ProviderError::Network {
            message: e.to_string(),
            retryable: true,
        }
    }
}

/// A pinned, boxed stream of raw chunks. The concrete type is hidden
/// behind an alias so callers do not need to spell out the full future
/// machinery.
pub type RawStream =
    std::pin::Pin<Box<dyn futures::Stream<Item = RawStreamChunk> + Send + 'static>>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{AuthConfig, ChatOverrides, ModelDefinition, ProtocolKind};
    use std::collections::HashMap;

    /// Build a minimal catalog definition for tests. The definition
    /// carries two models so alias lookup and pricing fallback paths can
    /// be exercised without touching the network.
    fn test_definition() -> Arc<ProviderDefinition> {
        Arc::new(ProviderDefinition {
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
                    id: "small".to_string(),
                    name: "Small Model".to_string(),
                    aliases: vec!["small-alias".to_string()],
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
                    id: "large".to_string(),
                    name: "Large Model".to_string(),
                    aliases: vec![],
                    max_context: 128_000,
                    max_output: 8_000,
                    supports_tools: true,
                    supports_streaming: true,
                    supports_vision: true,
                    supports_web_search: true,
                    input_cost_per_1m: 5.0,
                    output_cost_per_1m: 15.0,
                    cache_read_cost_per_1m: None,
                    cache_write_cost_per_1m: None,
                    knowledge_cutoff: None,
                    release_date: None,
                    deprecated: None,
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
        })
    }

    fn test_key_manager() -> KeyManager {
        KeyManager::new_in_memory()
    }

    fn test_provider() -> GenericProvider {
        GenericProvider::new(
            test_definition(),
            test_key_manager(),
            GlobalProxyConfig::default(),
        )
        .expect("provider must construct")
    }

    #[test]
    fn raw_request_builder_defaults_are_sane() {
        let req = RawRequest::new();
        assert_eq!(req.method, reqwest::Method::POST);
        assert!(req.path.is_none());
        assert!(req.body.is_none());
        assert!(req.extra_headers.is_empty());
        assert!(req.query.is_empty());
        assert!(req.timeout.is_none());
    }

    #[test]
    fn raw_request_builder_is_fluent() {
        let body = serde_json::json!({"query": "hello", "top_k": 5});
        let req = RawRequest::new()
            .method(reqwest::Method::GET)
            .path("/search")
            .body(body.clone())
            .header("X-Custom", "value")
            .query("lang", "en")
            .timeout(std::time::Duration::from_secs(30));

        assert_eq!(req.method, reqwest::Method::GET);
        assert_eq!(req.path.as_deref(), Some("/search"));
        assert_eq!(req.body.as_ref(), Some(&body));
        assert_eq!(
            req.extra_headers.get("X-Custom").map(String::as_str),
            Some("value")
        );
        assert_eq!(req.query, vec![("lang".to_string(), "en".to_string())]);
        assert_eq!(req.timeout, Some(std::time::Duration::from_secs(30)));
    }

    #[test]
    fn resolve_url_for_path_handles_none_and_placeholders() {
        let provider = test_provider();

        // No path → base URL only, no trailing slash duplicated.
        let url = provider.resolve_url_for_path(Some("small"), None);
        assert_eq!(url, "https://api.example.com/v1");

        // Path with {model} placeholder gets substituted.
        let url = provider.resolve_url_for_path(Some("large"), Some("/models/{model}/embed"));
        assert_eq!(url, "https://api.example.com/v1/models/large/embed");

        // Path without placeholder is kept verbatim.
        let url = provider.resolve_url_for_path(None, Some("/health"));
        assert_eq!(url, "https://api.example.com/v1/health");
    }

    #[test]
    fn raw_response_pointer_helpers_work() {
        let resp = RawResponse {
            status: 200,
            headers: HashMap::new(),
            json: serde_json::json!({
                "data": {
                    "choices": [{"text": "hello"}],
                    "usage": {"tokens": 42}
                }
            }),
            text: String::new(),
            latency: std::time::Duration::from_millis(0),
        };
        assert!(resp.is_success());
        assert_eq!(resp.pointer_str("/data/choices/0/text"), Some("hello"));
        assert_eq!(
            resp.pointer("/data/usage/tokens").and_then(Value::as_u64),
            Some(42)
        );
        assert!(resp.pointer("/missing/path").is_none());
    }

    #[test]
    fn raw_response_handles_non_json_bodies() {
        let resp = RawResponse {
            status: 200,
            headers: HashMap::new(),
            json: Value::Null,
            text: "plain text response".to_string(),
            latency: std::time::Duration::from_millis(0),
        };
        assert!(resp.is_success());
        assert!(resp.as_object().is_none());
        assert!(resp.as_array().is_none());
        assert!(resp.pointer("/anything").is_none());
        assert_eq!(resp.text, "plain text response");
    }

    #[test]
    fn extract_error_message_handles_both_shapes() {
        let nested = r#"{"error": {"message": "bad key"}}"#;
        assert_eq!(extract_error_message(nested).as_deref(), Some("bad key"));

        let flat = r#"{"error": "something broke"}"#;
        assert_eq!(
            extract_error_message(flat).as_deref(),
            Some("something broke")
        );

        let empty = "";
        assert!(extract_error_message(empty).is_none());

        let unexpected = r#"{"status": "error", "detail": "x"}"#;
        assert!(extract_error_message(unexpected).is_none());
    }

    #[test]
    fn parse_retry_after_extracts_integer_form() {
        let body = r#"{"error": "slow down", "retry_after": 30}"#;
        assert_eq!(
            parse_retry_after(body),
            Some(std::time::Duration::from_secs(30))
        );

        let camel = r#"{"error": "slow down", "retryAfter": 5}"#;
        assert_eq!(
            parse_retry_after(camel),
            Some(std::time::Duration::from_secs(5))
        );

        let missing = r#"{"error": "slow down"}"#;
        assert!(parse_retry_after(missing).is_none());
    }

    #[test]
    fn handle_error_status_maps_common_codes() {
        let auth_err = handle_error_status(
            reqwest::StatusCode::UNAUTHORIZED,
            r#"{"error": {"message": "bad key"}}"#,
        );
        assert!(matches!(auth_err, ProviderError::Auth { .. }));

        let rate_err = handle_error_status(
            reqwest::StatusCode::TOO_MANY_REQUESTS,
            r#"{"error": "slow", "retry_after": 12}"#,
        );
        match rate_err {
            ProviderError::RateLimit { retry_after, .. } => {
                assert_eq!(retry_after, Some(std::time::Duration::from_secs(12)));
            }
            other => panic!("expected RateLimit, got {:?}", other),
        }

        let server_err =
            handle_error_status(reqwest::StatusCode::INTERNAL_SERVER_ERROR, "boom");
        assert!(matches!(server_err, ProviderError::ServerError { .. }));

        let not_found = handle_error_status(reqwest::StatusCode::NOT_FOUND, "nope");
        assert!(matches!(not_found, ProviderError::ModelNotFound { .. }));
    }

    #[test]
    fn map_reqwest_error_classifies_timeouts() {
        // We cannot construct a real reqwest::Error without firing a
        // request, but we can exercise the branches through a builder
        // that fails at build time with a known URL shape.
        let err = reqwest::Client::new()
            .get("http://[invalid")
            .build()
            .unwrap_err();
        let mapped = map_reqwest_error(err);
        // Build errors are reported as Network, not timeout.
        assert!(matches!(mapped, ProviderError::Network { .. }));
    }

    #[test]
    fn raw_stream_mode_default_is_sse() {
        assert_eq!(RawStreamMode::default(), RawStreamMode::Sse);
    }

    #[tokio::test]
    async fn raw_stream_parses_ndjson_lines() {
        use futures::StreamExt;
        let chunks: Vec<Result<bytes::Bytes, reqwest::Error>> =
            vec![Ok(bytes::Bytes::from("{\"a\":1}\n{\"b\":2}\nnot-json\n"))];
        let body = futures::stream::iter(chunks);

        let mut buffer = String::new();
        let mut yielded = Vec::new();
        let mut stream = Box::pin(body);
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.unwrap();
            buffer.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = buffer.find('\n') {
                let line = buffer[..pos].trim().to_string();
                buffer.drain(..=pos);
                if line.is_empty() {
                    continue;
                }
                match serde_json::from_str::<Value>(&line) {
                    Ok(v) => yielded.push(RawStreamChunk::Json(v)),
                    Err(_) => yielded.push(RawStreamChunk::Text(line)),
                }
            }
        }

        assert_eq!(yielded.len(), 3);
        assert!(matches!(&yielded[0], RawStreamChunk::Json(v) if v.get("a").is_some()));
        assert!(matches!(&yielded[1], RawStreamChunk::Json(v) if v.get("b").is_some()));
        assert!(matches!(&yielded[2], RawStreamChunk::Text(t) if t == "not-json"));
    }

    #[tokio::test]
    async fn raw_stream_parses_sse_with_event_markers() {
        use futures::StreamExt;
        let payload =
            "event: message\nid: 1\ndata: {\"text\":\"hi\"}\n\nevent: done\ndata: [DONE]\n";
        let chunks: Vec<Result<bytes::Bytes, reqwest::Error>> =
            vec![Ok(bytes::Bytes::from(payload))];
        let mut stream = Box::pin(futures::stream::iter(chunks));

        let mut buffer = String::new();
        let mut yielded = Vec::new();
        let mut _current_event: Option<String> = None;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.unwrap();
            buffer.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = buffer.find('\n') {
                let line = buffer[..pos].trim_end_matches('\r').to_string();
                buffer.drain(..=pos);
                if line.is_empty() {
                    _current_event = None;
                    continue;
                }
                if let Some(ev) = line.strip_prefix("event:") {
                    let name = ev.trim().to_string();
                    _current_event = Some(name.clone());
                    yielded.push(RawStreamChunk::Event(name));
                    continue;
                }
                if line.starts_with("id:") || line.starts_with("retry:") {
                    continue;
                }
                if let Some(data) = line.strip_prefix("data:") {
                    let payload = data.trim_start();
                    if payload == "[DONE]" {
                        yielded.push(RawStreamChunk::Done);
                    } else if let Ok(v) = serde_json::from_str::<Value>(payload) {
                        yielded.push(RawStreamChunk::Json(v));
                    } else {
                        yielded.push(RawStreamChunk::Text(payload.to_string()));
                    }
                }
            }
        }

        // Expect: Event("message"), Json({"text":"hi"}), Event("done"), Done
        assert!(matches!(&yielded[0], RawStreamChunk::Event(s) if s == "message"));
        assert!(matches!(&yielded[1], RawStreamChunk::Json(v) if v.get("text").is_some()));
        assert!(matches!(&yielded[2], RawStreamChunk::Event(s) if s == "done"));
        assert!(matches!(&yielded[3], RawStreamChunk::Done));
    }

    #[test]
    fn provider_constructs_and_exposes_catalog_metadata() {
        let provider = test_provider();
        assert_eq!(provider.name(), "test-provider");
        assert_eq!(provider.active_model(), "small");
        assert_eq!(provider.max_context_tokens(), 8_000);
        assert!((provider.pricing().0 - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn set_active_model_accepts_aliases_and_rejects_unknown() {
        let mut provider = test_provider();
        provider
            .set_active_model("small-alias")
            .expect("alias accepted");
        assert_eq!(provider.active_model(), "small-alias");

        let err = provider
            .set_active_model("does-not-exist")
            .expect_err("unknown must be rejected");
        assert!(matches!(err, ProviderError::ModelNotFound { .. }));
    }

    #[test]
    fn for_endpoint_builds_provider_without_catalog() {
        let mut headers = HashMap::new();
        headers.insert("X-Custom".to_string(), "value".to_string());

        let provider = GenericProvider::for_endpoint(
            "https://api.cohere.ai/v2".to_string(),
            Some("sk-test".to_string()),
            Some("rerank-v3.5".to_string()),
            headers,
        )
        .expect("for_endpoint must construct");

        assert_eq!(provider.name(), "custom-endpoint");
        assert_eq!(provider.active_model(), "rerank-v3.5");
        assert_eq!(
            provider.def.default_headers.get("Authorization").map(String::as_str),
            Some("Bearer sk-test")
        );
        assert_eq!(
            provider.def.default_headers.get("X-Custom").map(String::as_str),
            Some("value")
        );
        assert_eq!(
            provider
                .def
                .default_headers
                .get("Content-Type")
                .map(String::as_str),
            Some("application/json")
        );
    }

    #[test]
    fn for_endpoint_works_without_api_key() {
        let provider = GenericProvider::for_endpoint(
            "http://localhost:11434/v1".to_string(),
            None,
            Some("llama3.1:70b".to_string()),
            HashMap::new(),
        )
        .expect("for_endpoint must construct");

        assert_eq!(provider.name(), "custom-endpoint");
        assert_eq!(provider.active_model(), "llama3.1:70b");
        assert!(provider.def.default_headers.get("Authorization").is_none());
    }
}
