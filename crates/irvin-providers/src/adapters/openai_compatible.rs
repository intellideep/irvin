//! OpenAI-compatible protocol adapter.
//!
//! This adapter implements the OpenAI Chat Completions wire format, which is
//! shared by OpenAI itself and by compatible providers such as DeepSeek,
//! OpenRouter, Qwen, Ollama and custom self-hosted endpoints. Per-provider
//! differences are handled through the catalog definition rather than through
//! separate adapters: the definition controls whether JSON mode and JSON
//! schema response formats are emitted, which field carries reasoning content,
//! how tools are formatted, and any extra body fields that must be merged into
//! or removed from the request.
//!
//! Authentication supports bearer tokens, custom headers and query parameters,
//! covering the schemes used across the compatible ecosystem. Streaming
//! consumes server-sent events where each chunk carries a delta object with
//! incremental content, optional reasoning_content for DeepSeek-style thinking
//! models, and tool call fragments keyed by index. The stream terminates with
//! the data [DONE] sentinel, at which point accumulated usage and finish
//! reason are emitted as a final chunk.

use super::{ProtocolAdapter, SseState};
use crate::catalog::{AuthConfig, ProviderDefinition};
use crate::traits::{
    ChatOptions, ChatResponse, Message, ProviderError, ProviderResult, StreamChunk, TokenUsage,
    Tool, ToolCall, ToolCallDelta, ToolChoice,
};
use serde_json::{json, Value};
use std::time::Duration;

/// Protocol adapter for OpenAI and OpenAI-compatible endpoints.
#[derive(Debug)]
pub struct OpenAiCompatibleAdapter;

impl OpenAiCompatibleAdapter {
    /// Serializes the conversation into the OpenAI messages array. Empty
    /// content is omitted so assistant messages that only carry tool calls
    /// stay valid, and optional fields are included only when present.
    fn serialize_messages(messages: &[Message]) -> Value {
        messages
            .iter()
            .map(|msg| {
                let mut obj = serde_json::Map::new();
                obj.insert("role".to_string(), json!(msg.role.to_string()));

                if !msg.content.is_empty() {
                    obj.insert("content".to_string(), json!(msg.content));
                }

                if let Some(ref name) = msg.name {
                    obj.insert("name".to_string(), json!(name));
                }

                if let Some(ref tool_calls) = msg.tool_calls {
                    let calls: Vec<Value> = tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                }
                            })
                        })
                        .collect();
                    obj.insert("tool_calls".to_string(), json!(calls));
                }

                if let Some(ref tool_call_id) = msg.tool_call_id {
                    obj.insert("tool_call_id".to_string(), json!(tool_call_id));
                }

                json!(obj)
            })
            .collect()
    }

    /// Converts internal tool definitions into the OpenAI function tool
    /// envelope, where the JSON Schema is nested under the function key.
    fn serialize_tools(tools: &[Tool]) -> Value {
        tools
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
            .collect()
    }

    /// Reads a usage object from a completion response or stream chunk,
    /// including provider-specific cache counters when present.
    fn parse_usage(value: &Value) -> TokenUsage {
        let prompt_tokens = value
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let completion_tokens = value
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let mut usage = TokenUsage::new(prompt_tokens, completion_tokens);
        usage.cache_read_tokens = value
            .get("cache_read_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        usage.cache_creation_tokens = value
            .get("cache_creation_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        usage
    }
}

#[async_trait::async_trait]
impl ProtocolAdapter for OpenAiCompatibleAdapter {
    fn kind(&self) -> &'static str {
        "openai"
    }

    fn build_body(
        &self,
        def: &ProviderDefinition,
        model: &str,
        messages: &[Message],
        opts: &ChatOptions,
        stream: bool,
    ) -> Value {
        let mut body = json!({
            "model": model,
            "messages": Self::serialize_messages(messages),
            "temperature": opts.temperature,
            "top_p": opts.top_p,
            "stream": stream,
        });

        if let Some(max_tokens) = opts.max_tokens {
            body["max_tokens"] = json!(max_tokens);
        }

        if !opts.stop.is_empty() {
            body["stop"] = json!(&opts.stop);
        }

        if opts.frequency_penalty != 0.0 {
            body["frequency_penalty"] = json!(opts.frequency_penalty);
        }

        if opts.presence_penalty != 0.0 {
            body["presence_penalty"] = json!(opts.presence_penalty);
        }

        if let Some(seed) = opts.seed {
            body["seed"] = json!(seed);
        }

        if let irvin_core::ResponseFormat::Json { schema, strict } = &opts.response_format {
            match schema {
                Some(s) if def.chat_overrides.supports_response_format_schema => {
                    body["response_format"] = json!({
                        "type": "json_schema",
                        "json_schema": { "schema": s, "strict": strict }
                    });
                }
                None if def.chat_overrides.supports_response_format_json => {
                    body["response_format"] = json!({"type": "json_object"});
                }
                _ => {}
            }
        }

        if !opts.tools.is_empty() && def.chat_overrides.tool_format == "openai" {
            body["tools"] = Self::serialize_tools(&opts.tools);
            body["tool_choice"] = match &opts.tool_choice {
                ToolChoice::Auto => json!("auto"),
                ToolChoice::None => json!("none"),
                ToolChoice::Required(name) => {
                    json!({"type": "function", "function": {"name": name}})
                }
            };
        }

        for (key, value) in &def.chat_overrides.body_extra {
            if value.is_null() {
                if let Some(obj) = body.as_object_mut() {
                    obj.remove(key);
                }
            } else {
                body[key] = value.clone();
            }
        }

        body
    }

    fn apply_auth(
        &self,
        req: reqwest::RequestBuilder,
        def: &ProviderDefinition,
        api_key: Option<&str>,
    ) -> reqwest::RequestBuilder {
        match (&def.auth, api_key) {
            (AuthConfig::Bearer { .. }, Some(key)) => {
                req.header("Authorization", format!("Bearer {}", key))
            }
            (AuthConfig::Header { header_name, .. }, Some(key)) => req.header(header_name, key),
            (AuthConfig::QueryParam { param_name, .. }, Some(key)) => {
                req.query(&[(param_name, key)])
            }
            _ => req,
        }
    }

    fn parse_response(
        &self,
        def: &ProviderDefinition,
        model: &str,
        body: &Value,
        latency: Duration,
    ) -> ProviderResult<ChatResponse> {
        let choice = body
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| ProviderError::InvalidResponse {
                message: "No choices in response".to_string(),
            })?;

        let message_obj = choice
            .get("message")
            .ok_or_else(|| ProviderError::InvalidResponse {
                message: "No message in choice".to_string(),
            })?;

        let content = message_obj
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();

        let reasoning_content = def
            .chat_overrides
            .reasoning_content_field
            .as_ref()
            .and_then(|field| message_obj.get(field))
            .and_then(|v| v.as_str())
            .map(String::from);

        let finish_reason = choice
            .get("finish_reason")
            .and_then(|f| f.as_str())
            .map(String::from);

        let tool_calls: Vec<ToolCall> = message_obj
            .get("tool_calls")
            .and_then(|tc| tc.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|tc| {
                        let function = tc.get("function")?;
                        Some(ToolCall {
                            id: tc.get("id")?.as_str()?.to_string(),
                            name: function.get("name")?.as_str()?.to_string(),
                            arguments: function.get("arguments")?.as_str()?.to_string(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        let message = if tool_calls.is_empty() {
            Message::assistant(content)
        } else {
            Message::assistant_with_tools(content, tool_calls)
        };

        let usage = body
            .get("usage")
            .map(Self::parse_usage)
            .unwrap_or_default();

        Ok(ChatResponse {
            message,
            usage,
            model: body
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or(model)
                .to_string(),
            finish_reason,
            latency,
            metadata: Default::default(),
            reasoning_content,
        })
    }

    fn parse_sse_line(
        &self,
        _def: &ProviderDefinition,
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

        let payload: Value = serde_json::from_str(data).ok()?;

        let Some(choice) = payload
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        else {
            return None;
        };

        if let Some(usage) = payload.get("usage") {
            state.usage = Some(Self::parse_usage(usage));
        }

        let delta = choice.get("delta")?;

        let mut chunks = Vec::new();

        if let Some(content) = delta.get("content").and_then(|c| c.as_str()) {
            if !content.is_empty() {
                chunks.push(StreamChunk::Content(content.to_string()));
            }
        }

        if let Some(reasoning) = delta.get("reasoning_content").and_then(|c| c.as_str()) {
            if !reasoning.is_empty() {
                chunks.push(StreamChunk::Reasoning(reasoning.to_string()));
            }
        }

        if let Some(tool_calls) = delta.get("tool_calls").and_then(|tc| tc.as_array()) {
            for tc in tool_calls {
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
        }

        if let Some(finish_reason) = choice.get("finish_reason").and_then(|f| f.as_str()) {
            state.finish_reason = Some(finish_reason.to_string());
        }

        if let Some(usage) = delta.get("usage") {
            state.usage = Some(Self::parse_usage(usage));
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
    use crate::traits::{Tool, ToolChoice};
    use std::time::Duration;

    fn adapter() -> OpenAiCompatibleAdapter {
        OpenAiCompatibleAdapter
    }

    fn definition() -> ProviderDefinition {
        let mut def = ProviderDefinition::default();
        def.chat_overrides.tool_format = "openai".to_string();
        def
    }

    fn options() -> ChatOptions {
        ChatOptions::default()
    }

    fn sse_state() -> SseState {
        SseState::default()
    }

    fn collect(
        adapter: &OpenAiCompatibleAdapter,
        data: &str,
        state: &mut SseState,
    ) -> Vec<StreamChunk> {
        adapter
            .parse_sse_line(&definition(), data, None, state)
            .expect("event should parse")
            .expect("event should not produce an error")
    }

    #[test]
    fn kind_identifies_openai_protocol() {
        assert_eq!(adapter().kind(), "openai");
    }

    #[test]
    fn build_body_emits_core_fields() {
        let body = adapter().build_body(
            &definition(),
            "gpt-4o",
            &[Message::user("hello")],
            &options(),
            true,
        );

        assert_eq!(body["model"], "gpt-4o");
        assert_eq!(body["stream"], true);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hello");
    }

    #[test]
    fn build_body_serializes_all_roles() {
        let call = ToolCall {
            id: "call_1".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Madrid"}"#.to_string(),
        };
        let mut tool_msg = Message::tool_result("21C", "call_1");
        tool_msg.name = Some("get_weather".to_string());

        let messages = vec![
            Message::system("be brief"),
            Message::user("hi"),
            Message::assistant_with_tools(String::new(), vec![call]),
            tool_msg,
        ];
        let body = adapter().build_body(&definition(), "m", &messages, &options(), false);

        let roles: Vec<&str> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "tool"]);

        let assistant = &body["messages"][2];
        assert!(assistant.get("content").is_none());
        assert!(assistant.get("tool_calls").is_some());

        let tool = &body["messages"][3];
        assert_eq!(tool["tool_call_id"], "21C");
        assert_eq!(tool["name"], "get_weather");
        assert_eq!(tool["content"], "call_1");

        let wire_call = &assistant["tool_calls"][0];
        assert_eq!(wire_call["id"], "call_1");
        assert_eq!(wire_call["type"], "function");
        assert_eq!(wire_call["function"]["name"], "get_weather");
        assert_eq!(wire_call["function"]["arguments"], r#"{"city":"Madrid"}"#);
    }

    #[test]
    fn build_body_omits_optional_sampling_fields_by_default() {
        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &options(), false);

        assert!(body.get("max_tokens").is_none());
        assert!(body.get("stop").is_none());
        assert!(body.get("frequency_penalty").is_none());
        assert!(body.get("presence_penalty").is_none());
        assert!(body.get("seed").is_none());
        assert!(body.get("response_format").is_none());
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn build_body_includes_sampling_fields_when_set() {
        let mut opts = options();
        opts.max_tokens = Some(512);
        opts.stop = vec!["END".to_string()];
        opts.frequency_penalty = 0.5;
        opts.presence_penalty = -0.25;
        opts.seed = Some(42);

        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);

        assert_eq!(body["max_tokens"], 512);
        assert_eq!(body["stop"], json!(["END"]));
        assert_eq!(body["frequency_penalty"], 0.5);
        assert_eq!(body["presence_penalty"], -0.25);
        assert_eq!(body["seed"], 42);
    }

    #[test]
    fn build_body_emits_json_object_format_only_when_supported() {
        let mut opts = options();
        opts.response_format = irvin_core::ResponseFormat::Json {
            schema: None,
            strict: false,
        };

        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert!(body.get("response_format").is_none());

        let mut def = definition();
        def.chat_overrides.supports_response_format_json = true;
        let body = adapter().build_body(&def, "m", &[Message::user("hi")], &opts, false);
        assert_eq!(body["response_format"], json!({"type": "json_object"}));
    }

    #[test]
    fn build_body_emits_json_schema_format_only_when_supported() {
        let mut opts = options();
        opts.response_format = irvin_core::ResponseFormat::Json {
            schema: Some(json!({"type": "object"})),
            strict: true,
        };

        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert!(body.get("response_format").is_none());

        let mut def = definition();
        def.chat_overrides.supports_response_format_schema = true;
        let body = adapter().build_body(&def, "m", &[Message::user("hi")], &opts, false);
        assert_eq!(body["response_format"]["type"], "json_schema");
        assert_eq!(body["response_format"]["json_schema"]["schema"], json!({"type": "object"}));
        assert_eq!(body["response_format"]["json_schema"]["strict"], true);
    }

    #[test]
    fn build_body_serializes_tools_and_choice_variants() {
        let mut opts = options();
        opts.tools = vec![Tool {
            name: "get_weather".to_string(),
            description: "Returns the weather".to_string(),
            parameters: json!({"type": "object"}),
            builtin: None,
        }];

        opts.tool_choice = ToolChoice::Auto;
        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["function"]["name"], "get_weather");
        assert_eq!(body["tools"][0]["function"]["parameters"], json!({"type": "object"}));
        assert_eq!(body["tool_choice"], "auto");

        opts.tool_choice = ToolChoice::None;
        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert_eq!(body["tool_choice"], "none");

        opts.tool_choice = ToolChoice::Required("get_weather".to_string());
        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert_eq!(
            body["tool_choice"],
            json!({"type": "function", "function": {"name": "get_weather"}})
        );
    }

    #[test]
    fn build_body_omits_tools_when_format_is_not_openai() {
        let mut def = definition();
        def.chat_overrides.tool_format = "anthropic".to_string();

        let mut opts = options();
        opts.tools = vec![Tool {
            name: "t".to_string(),
            description: "d".to_string(),
            parameters: json!({}),
            builtin: None,
        }];

        let body = adapter().build_body(&def, "m", &[Message::user("hi")], &opts, false);
        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn build_body_merges_and_removes_extra_fields() {
        let mut def = definition();
        def.chat_overrides
            .body_extra
            .insert("top_p".to_string(), json!(0.9));
        def.chat_overrides
            .body_extra
            .insert("custom_flag".to_string(), json!(true));

        let body = adapter().build_body(&def, "m", &[Message::user("hi")], &options(), false);
        assert_eq!(body["top_p"], 0.9);
        assert_eq!(body["custom_flag"], true);

        def.chat_overrides
            .body_extra
            .insert("top_p".to_string(), Value::Null);
        let body = adapter().build_body(&def, "m", &[Message::user("hi")], &options(), false);
        assert!(body.get("top_p").is_none());
        assert_eq!(body["custom_flag"], true);
    }

    #[test]
    fn parse_response_extracts_content_usage_and_finish_reason() {
        let body = json!({
            "model": "gpt-4o-2024-08-06",
            "choices": [{
                "message": {"role": "assistant", "content": "Hello there"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 6,
                "cache_read_tokens": 1024,
                "cache_creation_tokens": 128
            }
        });

        let resp = adapter()
            .parse_response(&definition(), "fallback", &body, Duration::from_millis(30))
            .expect("valid response");

        assert_eq!(resp.message.content, "Hello there");
        assert_eq!(resp.model, "gpt-4o-2024-08-06");
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        assert_eq!(resp.latency, Duration::from_millis(30));
        assert_eq!(resp.usage.prompt_tokens, 11);
        assert_eq!(resp.usage.completion_tokens, 6);
        assert_eq!(resp.usage.cache_read_tokens, Some(1024));
        assert_eq!(resp.usage.cache_creation_tokens, Some(128));
    }

    #[test]
    fn parse_response_falls_back_to_defaults_for_missing_fields() {
        let body = json!({"choices": [{"message": {}}]});
        let resp = adapter()
            .parse_response(&definition(), "requested-model", &body, Duration::ZERO)
            .expect("valid response");

        assert_eq!(resp.message.content, "");
        assert_eq!(resp.model, "requested-model");
        assert!(resp.finish_reason.is_none());
        assert!(resp.reasoning_content.is_none());
        assert_eq!(resp.usage, TokenUsage::default());
    }

    #[test]
    fn parse_response_reads_reasoning_content_from_configured_field() {
        let mut def = definition();
        def.chat_overrides.reasoning_content_field = Some("reasoning_content".to_string());

        let body = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "The answer is 4.",
                    "reasoning_content": "2 plus 2 is 4."
                },
                "finish_reason": "stop"
            }]
        });

        let resp = adapter()
            .parse_response(&def, "deepseek-reasoner", &body, Duration::ZERO)
            .expect("valid response");

        assert_eq!(resp.reasoning_content.as_deref(), Some("2 plus 2 is 4."));
        assert_eq!(resp.message.content, "The answer is 4.");
    }

    #[test]
    fn parse_response_ignores_reasoning_field_when_not_configured() {
        let body = json!({
            "choices": [{
                "message": {"content": "answer", "reasoning_content": "thoughts"}
            }]
        });

        let resp = adapter()
            .parse_response(&definition(), "m", &body, Duration::ZERO)
            .expect("valid response");
        assert!(resp.reasoning_content.is_none());
    }

    #[test]
    fn parse_response_extracts_tool_calls() {
        let body = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Lima\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });

        let resp = adapter()
            .parse_response(&definition(), "m", &body, Duration::ZERO)
            .expect("valid response");

        assert_eq!(resp.message.content, "");
        let calls = resp.message.tool_calls.expect("tool calls present");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_abc");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Lima"}"#);
    }

    #[test]
    fn parse_response_drops_incomplete_tool_calls() {
        let body = json!({
            "choices": [{
                "message": {
                    "tool_calls": [
                        {"type": "function", "function": {"name": "no_id", "arguments": "{}"}},
                        {"id": "call_x", "type": "function", "function": {"name": "no_args"}}
                    ]
                }
            }]
        });

        let resp = adapter()
            .parse_response(&definition(), "m", &body, Duration::ZERO)
            .expect("valid response");
        assert!(resp.message.tool_calls.is_none());
    }

    #[test]
    fn parse_response_rejects_malformed_bodies() {
        let missing_choices = adapter()
            .parse_response(&definition(), "m", &json!({}), Duration::ZERO)
            .expect_err("missing choices must fail");
        match missing_choices {
            ProviderError::InvalidResponse { message } => {
                assert_eq!(message, "No choices in response")
            }
            other => panic!("unexpected error variant: {other:?}"),
        }

        let missing_message = adapter()
            .parse_response(&definition(), "m", &json!({"choices": [{}]}), Duration::ZERO)
            .expect_err("missing message must fail");
        match missing_message {
            ProviderError::InvalidResponse { message } => {
                assert_eq!(message, "No message in choice")
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn sse_content_delta_produces_content_chunk() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"choices":[{"delta":{"role":"assistant","content":"Hello"},"index":0}]}"#,
            &mut state,
        );

        assert_eq!(chunks.len(), 1);
        assert!(matches!(&chunks[0], StreamChunk::Content(t) if t == "Hello"));
    }

    #[test]
    fn sse_empty_content_delta_is_ignored() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"choices":[{"delta":{"content":""},"index":0}]}"#,
            &mut state,
        );
        assert!(chunks.is_empty());
    }

    #[test]
    fn sse_reasoning_delta_produces_reasoning_chunk() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"choices":[{"delta":{"reasoning_content":"thinking hard"},"index":0}]}"#,
            &mut state,
        );

        assert_eq!(chunks.len(), 1);
        assert!(matches!(&chunks[0], StreamChunk::Reasoning(t) if t == "thinking hard"));
    }

    #[test]
    fn sse_tool_call_streams_id_then_name_then_argument_fragments() {
        let mut state = sse_state();

        let chunks = collect(
            &adapter(),
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]},"index":0}]}"#,
            &mut state,
        );
        assert_eq!(chunks.len(), 1);
        match &chunks[0] {
            StreamChunk::ToolCall(delta) => {
                assert_eq!(delta.index, 0);
                assert_eq!(delta.id.as_deref(), Some("call_1"));
                assert_eq!(delta.name.as_deref(), Some("get_weather"));
                assert_eq!(delta.arguments_delta.as_deref(), Some(""));
            }
            other => panic!("unexpected chunk: {other:?}"),
        }

        let chunks = collect(
            &adapter(),
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]},"index":0}]}"#,
            &mut state,
        );
        assert_eq!(chunks.len(), 1);
        match &chunks[0] {
            StreamChunk::ToolCall(delta) => {
                assert_eq!(delta.id.as_deref(), Some("call_1"));
                assert_eq!(delta.name.as_deref(), Some("get_weather"));
                assert_eq!(delta.arguments_delta.as_deref(), Some(r#"{"city":"#));
            }
            other => panic!("unexpected chunk: {other:?}"),
        }
    }

    #[test]
    fn sse_tool_call_arguments_without_prior_id_are_dropped() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]},"index":0}]}"#,
            &mut state,
        );
        assert!(chunks.is_empty());
        assert!(state.current_tool_call.is_none());
    }

    #[test]
    fn sse_records_finish_reason() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"choices":[{"delta":{},"finish_reason":"stop","index":0}]}"#,
            &mut state,
        );

        assert!(chunks.is_empty());
        assert_eq!(state.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn sse_done_sentinel_emits_final_chunk_with_state() {
        let mut state = sse_state();
        state.finish_reason = Some("stop".to_string());
        state.usage = Some(TokenUsage::new(10, 5));

        let chunks = collect(&adapter(), "[DONE]", &mut state);
        assert_eq!(chunks.len(), 1);
        match &chunks[0] {
            StreamChunk::Done {
                usage,
                finish_reason,
            } => {
                assert_eq!(finish_reason.as_deref(), Some("stop"));
                let usage = usage.as_ref().expect("usage carried into Done");
                assert_eq!(usage.prompt_tokens, 10);
                assert_eq!(usage.completion_tokens, 5);
            }
            other => panic!("unexpected chunk: {other:?}"),
        }
    }

    #[test]
    fn sse_done_sentinel_without_state_emits_empty_done() {
        let mut state = sse_state();
        let chunks = collect(&adapter(), "[DONE]", &mut state);

        assert_eq!(chunks.len(), 1);
        assert!(matches!(
            &chunks[0],
            StreamChunk::Done { usage: None, finish_reason: None }
        ));
    }

    #[test]
    fn sse_usage_only_chunk_with_empty_choices_is_discarded() {
        // Documents current behavior: the final OpenAI usage chunk carries an
        // empty choices array and is dropped before usage parsing is reached.
        let mut state = sse_state();
        assert!(adapter()
            .parse_sse_line(
                &definition(),
                r#"{"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":3}}"#,
                None,
                &mut state
            )
            .is_none());
        assert!(state.usage.is_none());
    }

    #[test]
    fn sse_malformed_json_is_skipped() {
        let mut state = sse_state();
        assert!(adapter()
            .parse_sse_line(&definition(), "not-json", None, &mut state)
            .is_none());
    }

    #[test]
    fn sse_chunk_without_delta_is_skipped() {
        let mut state = sse_state();
        assert!(adapter()
            .parse_sse_line(&definition(), r#"{"choices":[{"index":0}]}"#, None, &mut state)
            .is_none());
    }

    #[test]
    fn finalize_stream_returns_accumulated_usage() {
        let mut state = sse_state();
        state.usage = Some(TokenUsage::new(4, 9));

        let usage = adapter().finalize_stream(state).expect("usage present");
        assert_eq!(usage.prompt_tokens, 4);
        assert_eq!(usage.completion_tokens, 9);
    }

    #[test]
    fn finalize_stream_without_usage_returns_none() {
        assert!(adapter().finalize_stream(sse_state()).is_none());
    }
}
