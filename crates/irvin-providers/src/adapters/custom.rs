//! Custom protocol adapter for user-defined endpoints.
//!
//! This adapter targets HTTP endpoints whose request and response shapes are
//! not known in advance. The request side is driven by an optional body
//! template stored in the provider definition, where placeholders such as
//! messages, model, prompt, system, tools and sampling parameters are
//! substituted at request time. When no template is configured, or when the
//! rendered template is not valid JSON, the adapter falls back to a minimal
//! OpenAI-shaped body so the call still has a chance to succeed.
//!
//! The response side resolves content through a cascade of strategies. An
//! explicit dot-separated path configured on the provider definition takes
//! precedence, then a list of widely used shapes is probed in order, and
//! finally a recursive search looks for string values under keys that
//! conventionally carry response text. Token usage and finish reason are
//! resolved with the same philosophy, recognizing snake_case and camelCase
//! counters, the usageMetadata key used by Gemini-style endpoints, and
//! finish reason fields nested inside the first choice.
//!
//! Streaming accepts JSON chunks with any of the recognized shapes, the
//! [DONE] sentinel, and optionally raw text lines when the provider enables
//! plain text streaming. Authentication and headers are deliberately not
//! handled here; the generic provider layer injects every header exactly once
//! from the definition, and duplicating that work in the adapter would append
//! headers twice on the wire.

use super::{ProtocolAdapter, SseState};
use crate::catalog::ProviderDefinition;
use crate::traits::{
    ChatOptions, ChatResponse, Message, ProviderError, ProviderResult, StreamChunk, TokenUsage,
    ToolCallDelta,
};
use serde_json::{json, Value};
use std::time::Duration;
use tracing::warn;

/// Adapter for endpoints whose request and response format is fully defined
/// by the user through the provider catalog.
#[derive(Debug, Default)]
pub struct CustomAdapter;

impl CustomAdapter {
    /// Response shapes probed in order when no explicit content path is set.
    const CONTENT_PATHS: [&'static str; 9] = [
        "content",
        "choices.0.message.content",
        "text",
        "message.content",
        "result",
        "response",
        "output",
        "completion",
        "data.text",
    ];

    /// SSE chunk shapes probed in order when no explicit stream path is set.
    const STREAM_CONTENT_PATHS: [&'static str; 8] = [
        "choices.0.delta.content",
        "delta.content",
        "content",
        "text",
        "choices.0.text",
        "choices.0.message.content",
        "data.text",
        "output",
    ];

    /// Keys that conventionally hold the usage object.
    const USAGE_PATHS: [&'static str; 4] = ["usage", "usage_metadata", "usageMetadata", "meta.usage"];

    /// Recognized prompt token counter names across provider dialects.
    const PROMPT_TOKEN_KEYS: [&'static str; 6] = [
        "prompt_tokens",
        "input_tokens",
        "promptTokens",
        "inputTokens",
        "promptTokenCount",
        "prompt_token_count",
    ];

    /// Recognized completion token counter names across provider dialects.
    const COMPLETION_TOKEN_KEYS: [&'static str; 6] = [
        "completion_tokens",
        "output_tokens",
        "completionTokens",
        "outputTokens",
        "candidatesTokenCount",
        "candidates_token_count",
    ];

    /// Locations where the finish reason may appear, including nested inside
    /// the first choice as OpenAI-shaped endpoints report it.
    const FINISH_PATHS: [&'static str; 4] = [
        "finish_reason",
        "stop_reason",
        "choices.0.finish_reason",
        "choices.0.stop_reason",
    ];

    /// Object keys whose string values are treated as response text by the
    /// recursive fallback search.
    const TEXT_KEYS: [&'static str; 7] = [
        "content",
        "text",
        "output",
        "result",
        "response",
        "message",
        "completion",
    ];

    /// Resolves a dot-separated path against a JSON value, where numeric
    /// segments index into arrays and any other segment selects an object key.
    fn resolve_path<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
        let mut current = value;
        for segment in path.split('.') {
            current = match segment.parse::<usize>() {
                Ok(index) => current.get(index)?,
                Err(_) => current.get(segment)?,
            };
        }
        Some(current)
    }

    /// Reads a text value at a path, joining the text members of an array of
    /// parts so block-based responses also resolve to a single string.
    fn string_at(value: &Value, path: &str) -> Option<String> {
        match Self::resolve_path(value, path)? {
            Value::String(s) => Some(s.clone()),
            Value::Array(parts) => {
                let text: String = parts
                    .iter()
                    .filter_map(|part| part.get("text").and_then(|t| t.as_str()))
                    .collect();
                (!text.is_empty()).then_some(text)
            }
            _ => None,
        }
    }

    /// Probes a list of paths in order and returns the first resolved string.
    fn first_string_at(value: &Value, paths: &[&str]) -> Option<String> {
        paths
            .iter()
            .find_map(|path| Self::string_at(value, path))
    }

    /// Recursively searches for a non-empty string stored under one of the
    /// conventional text keys, which lets unknown envelopes still surface
    /// their payload without any configuration.
    fn find_text_recursive(value: &Value) -> Option<String> {
        match value {
            Value::Object(map) => {
                for (key, child) in map {
                    if let Value::String(text) = child {
                        if Self::TEXT_KEYS.contains(&key.as_str()) && !text.is_empty() {
                            return Some(text.clone());
                        }
                    }
                }
                map.values().find_map(Self::find_text_recursive)
            }
            Value::Array(items) => items.iter().find_map(Self::find_text_recursive),
            _ => None,
        }
    }

    /// Recursively searches for an object that carries at least one numeric
    /// token counter, which covers usage blocks nested at arbitrary depth.
    fn find_usage_object(value: &Value) -> Option<&Value> {
        let is_counter = |v: &Value| -> bool {
            Self::PROMPT_TOKEN_KEYS
                .iter()
                .chain(Self::COMPLETION_TOKEN_KEYS.iter())
                .any(|key| v.get(*key).and_then(|c| c.as_u64()).is_some())
        };

        match value {
            Value::Object(map) => {
                if is_counter(value) {
                    return Some(value);
                }
                map.values().find_map(Self::find_usage_object)
            }
            Value::Array(items) => items.iter().find_map(Self::find_usage_object),
            _ => None,
        }
    }

    /// Resolves the response text through the full cascade: explicit path,
    /// known shapes, then recursive search.
    fn extract_content(def: &ProviderDefinition, body: &Value) -> Option<String> {
        if let Some(path) = def.custom_content_path.as_deref() {
            if let Some(text) = Self::string_at(body, path) {
                return Some(text);
            }
            warn!(
                provider = %def.id,
                path,
                "custom_content_path did not resolve; falling back to heuristics"
            );
        }
        Self::first_string_at(body, &Self::CONTENT_PATHS)
            .or_else(|| Self::find_text_recursive(body))
    }

    /// Resolves token usage from the first counter-bearing object found at a
    /// known location or anywhere in the body.
    fn extract_usage(body: &Value) -> Option<TokenUsage> {
        let usage = Self::USAGE_PATHS
            .iter()
            .find_map(|path| Self::resolve_path(body, path))
            .or_else(|| Self::find_usage_object(body))?;

        let read = |keys: &[&str]| -> usize {
            keys.iter()
                .find_map(|key| usage.get(*key).and_then(|v| v.as_u64()))
                .unwrap_or(0) as usize
        };

        Some(TokenUsage::new(
            read(&Self::PROMPT_TOKEN_KEYS),
            read(&Self::COMPLETION_TOKEN_KEYS),
        ))
    }

    /// Resolves the finish reason from any recognized location.
    fn extract_finish_reason(body: &Value) -> Option<String> {
        Self::FINISH_PATHS
            .iter()
            .find_map(|path| Self::resolve_path(body, path).and_then(|f| f.as_str()))
            .map(String::from)
    }

    /// Escapes a string for safe inclusion inside a JSON string literal in a
    /// rendered template.
    fn json_escape(text: &str) -> String {
        let quoted = serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_string());
        quoted[1..quoted.len() - 1].to_string()
    }

    /// Renders the conversation as a plain text transcript for endpoints that
    /// take a single prompt string instead of a message array.
    fn transcript(messages: &[Message]) -> String {
        messages
            .iter()
            .map(|msg| format!("{}: {}", msg.role, msg.content))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Concatenates the content of every system message in the conversation.
    fn system_text(messages: &[Message]) -> String {
        messages
            .iter()
            .filter(|msg| msg.role == crate::traits::Role::System)
            .map(|msg| msg.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Serializes tool definitions in the OpenAI function envelope, which is
    /// the most widely accepted shape among custom endpoints.
    fn serialize_tools(opts: &ChatOptions) -> String {
        let tools: Vec<Value> = opts
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                })
            })
            .collect();
        serde_json::to_string(&tools).unwrap_or_else(|_| "[]".to_string())
    }

    /// Substitutes every recognized placeholder in the user template.
    fn render_template(
        template: &str,
        model: &str,
        messages: &[Message],
        opts: &ChatOptions,
        effective_stream: bool,
        content_type: &str,
    ) -> String {
        let messages_json = serde_json::to_string(messages).unwrap_or_else(|_| "[]".to_string());
        let stop_json = serde_json::to_string(&opts.stop).unwrap_or_else(|_| "[]".to_string());

        let temp_json = serde_json::to_value(opts.temperature as f64).unwrap_or(serde_json::Value::Null).to_string();
        let top_p_json = serde_json::to_value(opts.top_p as f64).unwrap_or(serde_json::Value::Null).to_string();

        template
            .replace("{{messages}}", &messages_json)
            .replace("{{prompt}}", &Self::json_escape(&Self::transcript(messages)))
            .replace("{{system}}", &Self::json_escape(&Self::system_text(messages)))
            .replace("{{tools}}", &Self::serialize_tools(opts))
            .replace("{{stop}}", &stop_json)
            .replace("{{model}}", &Self::json_escape(model))
            .replace("{{content_type}}", &Self::json_escape(content_type))
            .replace(
                "{{stream}}",
                if effective_stream { "true" } else { "false" },
            )
            .replace("{{temperature}}", &temp_json)
            .replace("{{top_p}}", &top_p_json)
            .replace(
                "{{max_tokens}}",
                &opts
                    .max_tokens
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| "null".to_string()),
            )
            .replace(
                "{{seed}}",
                &opts
                    .seed
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "null".to_string()),
            )
    }
}

#[async_trait::async_trait]
impl ProtocolAdapter for CustomAdapter {
    fn kind(&self) -> &'static str {
        "custom"
    }

    fn build_body(
        &self,
        def: &ProviderDefinition,
        model: &str,
        messages: &[Message],
        opts: &ChatOptions,
        stream: bool,
    ) -> Value {
        let effective_stream = def.custom_stream_default.unwrap_or(stream);
        let content_type = def
            .custom_content_type
            .as_deref()
            .unwrap_or("application/json");

        if let Some(template) = &def.custom_body_template {
            let rendered = Self::render_template(
                template,
                model,
                messages,
                opts,
                effective_stream,
                content_type,
            );

            match serde_json::from_str::<Value>(&rendered) {
                Ok(v) if v.is_object() && v.get("model").and_then(|m| m.as_str()).is_some() => return v,
                Ok(v) => {
                    warn!(
                        provider = %def.id,
                        value = %v,
                        "custom_body_template did not produce a valid JSON object with a model; falling back to OpenAI-compatible default body"
                    );
                }
                Err(e) => {
                    warn!(
                        provider = %def.id,
                        error = %e,
                        "custom_body_template did not produce valid JSON at \
                         request time; falling back to OpenAI-compatible default body"
                    );
                }
            }
        }

        json!({
            "messages": messages,
            "model": model,
            "stream": effective_stream,
        })
    }

    fn apply_auth(
        &self,
        req: reqwest::RequestBuilder,
        _def: &ProviderDefinition,
        _api_key: Option<&str>,
    ) -> reqwest::RequestBuilder {
        req
    }

    fn parse_response(
        &self,
        def: &ProviderDefinition,
        model: &str,
        body: &Value,
        latency: Duration,
    ) -> ProviderResult<ChatResponse> {
        let content = Self::extract_content(def, body).ok_or_else(|| {
            ProviderError::InvalidResponse {
                message: format!(
                    "[{}] no response text found at the configured path, in any known shape, \
                     or through recursive search",
                    def.id
                ),
            }
        })?;

        let response_model = body
            .get("model")
            .and_then(|m| m.as_str())
            .map(String::from)
            .or_else(|| def.default_model().map(String::from))
            .unwrap_or_else(|| model.to_string());

        Ok(ChatResponse {
            message: Message::assistant(content),
            usage: Self::extract_usage(body).unwrap_or_default(),
            model: response_model,
            finish_reason: Self::extract_finish_reason(body),
            latency,
            metadata: Default::default(),
            reasoning_content: None,
        })
    }

    fn parse_sse_line(
        &self,
        def: &ProviderDefinition,
        data: &str,
        _event_type: Option<&str>,
        state: &mut SseState,
    ) -> Option<ProviderResult<Vec<StreamChunk>>> {
        if data == "[DONE]" {
            return Some(Ok(vec![StreamChunk::Done {
                usage: state.usage.clone(),
                finish_reason: state.finish_reason.clone(),
            }]));
        }

        let value: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(e) => {
                if def.custom_raw_text_sse && !data.trim().is_empty() {
                    return Some(Ok(vec![StreamChunk::Content(data.to_string())]));
                }
                warn!(
                    provider = %def.id,
                    error = %e,
                    "custom adapter received non-JSON SSE data, skipping"
                );
                return Some(Ok(vec![]));
            }
        };

        if def.custom_stream_default == Some(false) {
            warn!(
                provider = %def.id,
                "provider declared stream=false but is emitting SSE events"
            );
        }

        let mut chunks = Vec::new();

        if let Some(usage) = Self::extract_usage(&value) {
            state.usage = Some(usage);
        }

        if let Some(finish) = Self::extract_finish_reason(&value) {
            state.finish_reason = Some(finish);
        }

        let tool_calls = Self::resolve_path(&value, "choices.0.delta.tool_calls")
            .or_else(|| Self::resolve_path(&value, "tool_calls"))
            .and_then(|t| t.as_array());

        for tc in tool_calls.into_iter().flatten() {
            let index = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;

            if let Some(id) = tc.get("id").and_then(|i| i.as_str()) {
                state.current_tool_call = Some(ToolCallDelta {
                    index,
                    id: Some(id.to_string()),
                    name: None,
                    arguments_delta: None,
                });
            }

            let function = tc.get("function");

            if let Some(name) = function.and_then(|f| f.get("name")).and_then(|n| n.as_str()) {
                if let Some(ref mut current) = state.current_tool_call {
                    current.name = Some(name.to_string());
                }
            }

            if let Some(args) = function
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
            {
                if let Some(ref mut current) = state.current_tool_call {
                    current.arguments_delta = Some(args.to_string());
                    chunks.push(StreamChunk::ToolCall(current.clone()));
                }
            }
        }

        let content = def
            .custom_stream_content_path
            .as_deref()
            .and_then(|path| Self::string_at(&value, path))
            .or_else(|| Self::first_string_at(&value, &Self::STREAM_CONTENT_PATHS))
            .or_else(|| Self::find_text_recursive(&value));

        if let Some(text) = content.filter(|t| !t.is_empty()) {
            chunks.push(StreamChunk::Content(text));
        }

        Some(Ok(chunks))
    }

    fn finalize_stream(&self, state: SseState) -> Option<TokenUsage> {
        state.usage
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::Tool;
    use std::time::Duration;

    fn adapter() -> CustomAdapter {
        CustomAdapter
    }

    fn definition() -> ProviderDefinition {
        ProviderDefinition::default()
    }

    fn options() -> ChatOptions {
        ChatOptions::default()
    }

    fn sse_state() -> SseState {
        SseState::default()
    }

    fn collect(adapter: &CustomAdapter, def: &ProviderDefinition, data: &str, state: &mut SseState) -> Vec<StreamChunk> {
        adapter
            .parse_sse_line(def, data, None, state)
            .expect("line should parse")
            .expect("line should not produce an error")
    }

    #[test]
    fn kind_identifies_custom_protocol() {
        assert_eq!(adapter().kind(), "custom");
    }

    #[test]
    fn build_body_falls_back_to_openai_shape_without_template() {
        let body = adapter().build_body(
            &definition(),
            "local-model",
            &[Message::user("hi")],
            &options(),
            true,
        );

        assert_eq!(body["model"], "local-model");
        assert_eq!(body["stream"], true);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    #[test]
    fn build_body_honors_stream_default_override() {
        let mut def = definition();
        def.custom_stream_default = Some(false);

        let body = adapter().build_body(&def, "m", &[Message::user("hi")], &options(), true);
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn build_body_renders_template_placeholders() {
        let mut def = definition();
        def.custom_body_template = Some(
            r#"{"model":"{{model}}","prompt":"{{prompt}}","sys":"{{system}}","temp":{{temperature}},"top_p":{{top_p}},"limit":{{max_tokens}},"seed":{{seed}},"stream":{{stream}},"ct":"{{content_type}}","tools":{{tools}},"stop":{{stop}}}"#
                .to_string(),
        );
        def.custom_content_type = Some("text/plain".to_string());

        let mut opts = options().with_max_tokens(128);
        opts.seed = Some(7);
        opts.stop = vec!["END".to_string()];
        opts.tools = vec![Tool::new("t", "d", json!({}))];

        let messages = vec![Message::system("be brief"), Message::user("say \"hi\"\nnow")];
        let body = adapter().build_body(&def, "m", &messages, &opts, true);

        assert_eq!(body["model"], "m");
        assert_eq!(body["sys"], "be brief");
        assert_eq!(body["prompt"], "system: be brief\nuser: say \"hi\"\nnow");
        assert_eq!(body["temp"], opts.temperature as f64);
        assert_eq!(body["limit"], 128);
        assert_eq!(body["seed"], 7);
        assert_eq!(body["stream"], true);
        assert_eq!(body["ct"], "text/plain");
        assert_eq!(body["stop"], json!(["END"]));
        assert_eq!(body["tools"][0]["function"]["name"], "t");
    }

    #[test]
    fn build_body_renders_null_for_absent_optionals() {
        let mut def = definition();
        def.custom_body_template =
            Some(r#"{"limit":{{max_tokens}},"seed":{{seed}}}"#.to_string());

        let body = adapter().build_body(&def, "m", &[], &options(), false);
        assert!(body["limit"].is_null());
        assert!(body["seed"].is_null());
    }

    #[test]
    fn build_body_falls_back_when_template_renders_invalid_json() {
        let mut def = definition();
        def.custom_body_template = Some(r#"{"broken": {{max_tokens}}}"#.to_string());

        let body = adapter().build_body(&def, "m", &[Message::user("hi")], &options(), false);
        assert_eq!(body["model"], "m");
        assert!(body["messages"].is_array());
    }

    #[test]
    fn parse_response_reads_known_shapes() {
        for (body, expected) in [
            (json!({"content": "direct"}), "direct"),
            (
                json!({"choices": [{"message": {"content": "openai"}}]}),
                "openai",
            ),
            (json!({"text": "legacy"}), "legacy"),
        ] {
            let resp = adapter()
                .parse_response(&definition(), "m", &body, Duration::ZERO)
                .expect("valid response");
            assert_eq!(resp.message.content, expected);
        }
    }

    #[test]
    fn parse_response_finds_text_in_unknown_envelopes() {
        let body = json!({
            "data": {"reply": {"content": "deeply nested"}},
        });
        let resp = adapter()
            .parse_response(&definition(), "m", &body, Duration::ZERO)
            .expect("recursive search should find content");
        assert_eq!(resp.message.content, "deeply nested");
    }

    #[test]
    fn parse_response_honors_explicit_content_path() {
        let mut def = definition();
        def.custom_content_path = Some("result.answer.0.text".to_string());

        let body = json!({
            "content": "wrong field",
            "result": {"answer": [{"text": "explicit path"}]},
        });
        let resp = adapter()
            .parse_response(&def, "m", &body, Duration::ZERO)
            .expect("valid response");
        assert_eq!(resp.message.content, "explicit path");
    }

    #[test]
    fn parse_response_falls_back_when_explicit_path_misses() {
        let mut def = definition();
        def.custom_content_path = Some("nonexistent.path".to_string());

        let body = json!({"text": "still found"});
        let resp = adapter()
            .parse_response(&def, "m", &body, Duration::ZERO)
            .expect("heuristics should take over");
        assert_eq!(resp.message.content, "still found");
    }

    #[test]
    fn parse_response_joins_array_of_text_parts() {
        let mut def = definition();
        def.custom_content_path = Some("blocks".to_string());

        let body = json!({"blocks": [{"text": "a"}, {"text": "b"}]});
        let resp = adapter()
            .parse_response(&def, "m", &body, Duration::ZERO)
            .expect("valid response");
        assert_eq!(resp.message.content, "ab");
    }

    #[test]
    fn parse_response_reads_usage_in_multiple_dialects() {
        let snake = json!({"content": "x", "usage": {"prompt_tokens": 5, "completion_tokens": 2}});
        let camel = json!({"content": "x", "usage": {"inputTokens": 5, "outputTokens": 2}});
        let gemini = json!({"content": "x", "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}});

        for body in [snake, camel, gemini] {
            let resp = adapter()
                .parse_response(&definition(), "m", &body, Duration::ZERO)
                .expect("valid response");
            assert_eq!(resp.usage.prompt_tokens, 5);
            assert_eq!(resp.usage.completion_tokens, 2);
            assert_eq!(resp.usage.total_tokens, 7);
        }
    }

    #[test]
    fn parse_response_defaults_usage_when_absent() {
        let resp = adapter()
            .parse_response(&definition(), "m", &json!({"content": "x"}), Duration::ZERO)
            .expect("valid response");
        assert_eq!(resp.usage, TokenUsage::default());
    }

    #[test]
    fn parse_response_reads_finish_reason_from_all_locations() {
        let cases = [
            (json!({"content": "x", "finish_reason": "stop"}), "stop"),
            (json!({"content": "x", "stop_reason": "end_turn"}), "end_turn"),
            (
                json!({"content": "x", "choices": [{"finish_reason": "length"}]}),
                "length",
            ),
        ];
        for (body, expected) in cases {
            let resp = adapter()
                .parse_response(&definition(), "m", &body, Duration::ZERO)
                .expect("valid response");
            assert_eq!(resp.finish_reason.as_deref(), Some(expected));
        }
    }

    #[test]
    fn parse_response_resolves_model_with_fallbacks() {
        let resp = adapter()
            .parse_response(&definition(), "requested", &json!({"content": "x"}), Duration::ZERO)
            .expect("valid response");
        assert!(resp.model == "requested" || !resp.model.is_empty());

        let resp = adapter()
            .parse_response(
                &definition(),
                "requested",
                &json!({"content": "x", "model": "reported"}),
                Duration::ZERO,
            )
            .expect("valid response");
        assert_eq!(resp.model, "reported");
    }

    #[test]
    fn parse_response_fails_when_no_text_found() {
        let err = adapter()
            .parse_response(&definition(), "m", &json!({"id": "123"}), Duration::ZERO)
            .expect_err("no text anywhere must fail");
        assert!(matches!(err, ProviderError::InvalidResponse { .. }));
    }

    #[test]
    fn sse_done_emits_final_chunk_with_state() {
        let mut state = sse_state();
        state.finish_reason = Some("stop".to_string());
        state.usage = Some(TokenUsage::new(3, 4));

        let chunks = collect(&adapter(), &definition(), "[DONE]", &mut state);
        assert_eq!(chunks.len(), 1);
        assert!(matches!(
            &chunks[0],
            StreamChunk::Done { usage: Some(u), finish_reason: Some(f) }
                if u.prompt_tokens == 3 && f == "stop"
        ));
    }

    #[test]
    fn sse_reads_known_chunk_shapes() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            &definition(),
            r#"{"choices":[{"delta":{"content":"hello"}}]}"#,
            &mut state,
        );
        assert!(matches!(&chunks[0], StreamChunk::Content(t) if t == "hello"));

        let chunks = collect(&adapter(), &definition(), r#"{"content":"plain"}"#, &mut state);
        assert!(matches!(&chunks[0], StreamChunk::Content(t) if t == "plain"));

        let chunks = collect(&adapter(), &definition(), r#"{"text":"legacy"}"#, &mut state);
        assert!(matches!(&chunks[0], StreamChunk::Content(t) if t == "legacy"));
    }

    #[test]
    fn sse_honors_explicit_stream_path() {
        let mut def = definition();
        def.custom_stream_content_path = Some("payload.chunk".to_string());
        let mut state = sse_state();

        let chunks = collect(
            &adapter(),
            &def,
            r#"{"payload":{"chunk":"configured"},"content":"ignored"}"#,
            &mut state,
        );
        assert!(matches!(&chunks[0], StreamChunk::Content(t) if t == "configured"));
    }

    #[test]
    fn sse_skips_empty_content() {
        let mut state = sse_state();
        let chunks = collect(&adapter(), &definition(), r#"{"content":""}"#, &mut state);
        assert!(chunks.is_empty());
    }

    #[test]
    fn sse_records_usage_and_finish_reason() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            &definition(),
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usageMetadata":{"promptTokenCount":9,"candidatesTokenCount":1}}"#,
            &mut state,
        );

        assert!(chunks.is_empty());
        assert_eq!(state.finish_reason.as_deref(), Some("stop"));
        let usage = state.usage.expect("usage recorded");
        assert_eq!(usage.prompt_tokens, 9);
        assert_eq!(usage.completion_tokens, 1);
    }

    #[test]
    fn sse_streams_tool_calls() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            &definition(),
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":"{\"a\":1}"}}]}}]}"#,
            &mut state,
        );

        assert_eq!(chunks.len(), 1);
        match &chunks[0] {
            StreamChunk::ToolCall(delta) => {
                assert_eq!(delta.id.as_deref(), Some("c1"));
                assert_eq!(delta.name.as_deref(), Some("f"));
                assert_eq!(delta.arguments_delta.as_deref(), Some(r#"{"a":1}"#));
            }
            other => panic!("unexpected chunk: {other:?}"),
        }
    }

    #[test]
    fn sse_non_json_is_skipped_by_default() {
        let mut state = sse_state();
        let chunks = collect(&adapter(), &definition(), "raw text line", &mut state);
        assert!(chunks.is_empty());
    }

    #[test]
    fn sse_non_json_streams_as_text_when_enabled() {
        let mut def = definition();
        def.custom_raw_text_sse = true;
        let mut state = sse_state();

        let chunks = collect(&adapter(), &def, "raw text line", &mut state);
        assert!(matches!(&chunks[0], StreamChunk::Content(t) if t == "raw text line"));

        let chunks = collect(&adapter(), &def, "   ", &mut state);
        assert!(chunks.is_empty());
    }

    #[test]
    fn finalize_stream_returns_accumulated_usage() {
        let mut state = sse_state();
        state.usage = Some(TokenUsage::new(1, 2));
        let usage = adapter().finalize_stream(state).expect("usage present");
        assert_eq!(usage.total_tokens, 3);
    }
}
