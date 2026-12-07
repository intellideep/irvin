//! Anthropic protocol adapter.
//!
//! This adapter translates the internal chat representation into the Anthropic
//! Messages API wire format. System messages are lifted out of the conversation
//! and sent through the dedicated system parameter unless the provider
//! definition asks for them to remain inline as messages. Assistant tool calls
//! become tool_use blocks and tool responses become tool_result blocks carried
//! inside a user message, matching the role structure Anthropic expects.
//!
//! Streaming follows the Anthropic server-sent event protocol. The adapter
//! understands content_block_start, content_block_delta and message_delta
//! events, and maps text_delta, thinking_delta and input_json_delta payloads
//! onto the internal stream chunk types. Thinking blocks returned by extended
//! thinking models are surfaced as reasoning content, and cache usage counters
//! reported in the usage object are propagated to the caller. Note that the
//! adapter reads cache statistics but does not emit cache_control breakpoints,
//! so prompt caching only takes effect when the upstream request already
//! includes cached content.

use super::{ProtocolAdapter, SseState};
use crate::catalog::{AuthConfig, ProviderDefinition};
use crate::traits::{
    ChatOptions, ChatResponse, Message, ProviderError, ProviderResult, Role, StreamChunk,
    TokenUsage, Tool, ToolCall, ToolCallDelta, ToolChoice,
};
use serde_json::{json, Value};
use std::time::Duration;

/// Protocol adapter for the Anthropic Messages API.
#[derive(Debug)]
pub struct AnthropicAdapter;

impl AnthropicAdapter {
    /// Converts the internal tool definitions into the Anthropic tool schema,
    /// where JSON Schema parameters are carried under the input_schema key.
    fn serialize_tools(tools: &[Tool]) -> Value {
        tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect()
    }

    /// Reads a usage object from either a non-streaming response body or a
    /// message_delta event, including the prompt caching counters when present.
    fn parse_usage(value: &Value) -> TokenUsage {
        let prompt_tokens = value
            .get("input_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let completion_tokens = value
            .get("output_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let mut usage = TokenUsage::new(prompt_tokens, completion_tokens);
        usage.cache_read_tokens = value
            .get("cache_read_input_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        usage.cache_creation_tokens = value
            .get("cache_creation_input_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        usage
    }
}

#[async_trait::async_trait]
impl ProtocolAdapter for AnthropicAdapter {
    fn kind(&self) -> &'static str {
        "anthropic"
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
            "max_tokens": opts.max_tokens.unwrap_or(4096),
            "stream": stream,
        });

        let mut anthropic_messages = Vec::new();
        let mut system_content = Vec::new();

        for msg in messages {
            match msg.role {
                Role::System => {
                    if def.chat_overrides.system_as_message {
                        anthropic_messages.push(json!({
                            "role": "system",
                            "content": msg.content,
                        }));
                    } else {
                        system_content.push(json!({
                            "type": "text",
                            "text": msg.content,
                        }));
                    }
                }
                Role::User => {
                    anthropic_messages.push(json!({
                        "role": "user",
                        "content": [{
                            "type": "text",
                            "text": msg.content,
                        }],
                    }));
                }
                Role::Assistant => {
                    let mut content = Vec::new();

                    if !msg.content.is_empty() {
                        content.push(json!({
                            "type": "text",
                            "text": msg.content,
                        }));
                    }

                    if let Some(ref tool_calls) = msg.tool_calls {
                        for tc in tool_calls {
                            content.push(json!({
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": serde_json::from_str::<Value>(&tc.arguments)
                                    .unwrap_or(json!({})),
                            }));
                        }
                    }

                    anthropic_messages.push(json!({
                        "role": "assistant",
                        "content": content,
                    }));
                }
                Role::Tool => {
                    anthropic_messages.push(json!({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": msg.tool_call_id.as_deref().unwrap_or(""),
                            "content": msg.content,
                        }],
                    }));
                }
            }
        }

        if !system_content.is_empty() {
            body["system"] = json!(system_content);
        }

        body["messages"] = json!(anthropic_messages);

        body["temperature"] = json!(opts.temperature);
        body["top_p"] = json!(opts.top_p);

        if !opts.stop.is_empty() {
            body["stop_sequences"] = json!(&opts.stop);
        }

        if !opts.tools.is_empty() && def.chat_overrides.tool_format == "anthropic" {
            body["tools"] = Self::serialize_tools(&opts.tools);

            body["tool_choice"] = match &opts.tool_choice {
                ToolChoice::Auto => json!({"type": "auto"}),
                ToolChoice::None => json!({"type": "none"}),
                ToolChoice::Required(name) => json!({"type": "tool", "name": name}),
            };
        }

        if let irvin_core::ResponseFormat::Json { .. } = &opts.response_format {
            body["response_format"] = json!({"type": "json_object"});
        }

        body
    }

    fn apply_auth(
        &self,
        req: reqwest::RequestBuilder,
        def: &ProviderDefinition,
        api_key: Option<&str>,
    ) -> reqwest::RequestBuilder {
        match &def.auth {
            AuthConfig::Header { header_name, .. } => match api_key {
                Some(key) => req.header(header_name, key),
                None => req,
            },
            _ => req,
        }
    }

    fn parse_response(
        &self,
        _def: &ProviderDefinition,
        model: &str,
        body: &Value,
        latency: Duration,
    ) -> ProviderResult<ChatResponse> {
        let content_array = body
            .get("content")
            .and_then(|c| c.as_array())
            .ok_or_else(|| ProviderError::InvalidResponse {
                message: "No content in response".to_string(),
            })?;

        let mut content = String::new();
        let mut reasoning_content = None;
        let mut tool_calls = Vec::new();

        for block in content_array {
            match block.get("type").and_then(|t| t.as_str()) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                        content.push_str(text);
                    }
                }
                Some("thinking") => {
                    if let Some(thinking) = block.get("thinking").and_then(|t| t.as_str()) {
                        reasoning_content = Some(thinking.to_string());
                    }
                }
                Some("tool_use") => {
                    let id = block
                        .get("id")
                        .and_then(|i| i.as_str())
                        .unwrap_or("")
                        .to_string();
                    let name = block
                        .get("name")
                        .and_then(|n| n.as_str())
                        .unwrap_or("")
                        .to_string();
                    let input = block.get("input").cloned().unwrap_or(json!({}));

                    tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments: input.to_string(),
                    });
                }
                _ => {}
            }
        }

        let message = if tool_calls.is_empty() {
            Message::assistant(content)
        } else {
            Message::assistant_with_tools(content, tool_calls)
        };

        let usage = body
            .get("usage")
            .map(Self::parse_usage)
            .unwrap_or_default();

        let stop_reason = body
            .get("stop_reason")
            .and_then(|s| s.as_str())
            .map(String::from);

        Ok(ChatResponse {
            message,
            usage,
            model: body
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or(model)
                .to_string(),
            finish_reason: stop_reason,
            latency,
            metadata: Default::default(),
            reasoning_content,
        })
    }

    fn parse_sse_line(
        &self,
        _def: &ProviderDefinition,
        data: &str,
        event_type: Option<&str>,
        state: &mut SseState,
    ) -> Option<ProviderResult<Vec<StreamChunk>>> {
        let event = event_type.unwrap_or("message_delta");
        let value: Value = serde_json::from_str(data).ok()?;

        let mut chunks = Vec::new();

        match event {
            "content_block_start" => {
                let block = value.get("content_block")?;
                if block.get("type").and_then(|t| t.as_str()) == Some("tool_use") {
                    let id = block.get("id")?.as_str()?.to_string();
                    let name = block.get("name")?.as_str()?.to_string();
                    let index = value.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;

                    state.current_tool_call = Some(ToolCallDelta {
                        index,
                        id: Some(id),
                        name: Some(name),
                        arguments_delta: None,
                    });
                }
            }
            "content_block_delta" => {
                let delta = value.get("delta")?;

                match delta.get("type").and_then(|t| t.as_str()) {
                    Some("text_delta") => {
                        if let Some(text) = delta.get("text").and_then(|t| t.as_str()) {
                            chunks.push(StreamChunk::Content(text.to_string()));
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(thinking) = delta.get("thinking").and_then(|t| t.as_str()) {
                            chunks.push(StreamChunk::Reasoning(thinking.to_string()));
                        }
                    }
                    Some("input_json_delta") => {
                        let partial_json = delta.get("partial_json").and_then(|j| j.as_str())?;
                        if let Some(ref mut current) = state.current_tool_call {
                            current.arguments_delta = Some(partial_json.to_string());
                            chunks.push(StreamChunk::ToolCall(current.clone()));
                        }
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                let stop_reason = value
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(|s| s.as_str());
                if let Some(stop_reason) = stop_reason {
                    state.finish_reason = Some(stop_reason.to_string());
                }

                if let Some(usage) = value.get("usage") {
                    state.usage = Some(Self::parse_usage(usage));
                }
            }
            _ => {}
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

    fn adapter() -> AnthropicAdapter {
        AnthropicAdapter
    }

    fn definition() -> ProviderDefinition {
        let mut def = ProviderDefinition::default();
        def.chat_overrides.tool_format = "anthropic".to_string();
        def
    }

    fn options() -> ChatOptions {
        ChatOptions::default()
    }

    fn sse_state() -> SseState {
        SseState::default()
    }

    fn collect(
        adapter: &AnthropicAdapter,
        data: &str,
        event: Option<&str>,
        state: &mut SseState,
    ) -> Vec<StreamChunk> {
        adapter
            .parse_sse_line(&definition(), data, event, state)
            .expect("event should parse")
            .expect("event should not produce an error")
    }

    #[test]
    fn kind_identifies_anthropic_protocol() {
        assert_eq!(adapter().kind(), "anthropic");
    }

    #[test]
    fn build_body_uses_defaults_for_model_and_max_tokens() {
        let messages = vec![Message::user("hello")];
        let body = adapter().build_body(&definition(), "claude-sonnet-4", &messages, &options(), false);

        assert_eq!(body["model"], "claude-sonnet-4");
        assert_eq!(body["max_tokens"], 4096);
        assert_eq!(body["stream"], false);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"][0]["type"], "text");
        assert_eq!(body["messages"][0]["content"][0]["text"], "hello");
    }

    #[test]
    fn build_body_lifts_system_message_into_system_parameter() {
        let messages = vec![Message::system("be brief"), Message::user("hi")];
        let body = adapter().build_body(&definition(), "claude-sonnet-4", &messages, &options(), false);

        assert_eq!(body["system"][0]["type"], "text");
        assert_eq!(body["system"][0]["text"], "be brief");
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn build_body_keeps_system_inline_when_override_enabled() {
        let mut def = definition();
        def.chat_overrides.system_as_message = true;

        let messages = vec![Message::system("be brief"), Message::user("hi")];
        let body = adapter().build_body(&def, "claude-sonnet-4", &messages, &options(), false);

        assert!(body.get("system").is_none());
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "be brief");
    }

    #[test]
    fn build_body_maps_assistant_tool_calls_to_tool_use_blocks() {
        let call = ToolCall {
            id: "toolu_1".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Madrid"}"#.to_string(),
        };
        let messages = vec![Message::assistant_with_tools("checking".to_string(), vec![call])];
        let body = adapter().build_body(&definition(), "claude-sonnet-4", &messages, &options(), false);

        let content = &body["messages"][0]["content"];
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "checking");
        assert_eq!(content[1]["type"], "tool_use");
        assert_eq!(content[1]["id"], "toolu_1");
        assert_eq!(content[1]["name"], "get_weather");
        assert_eq!(content[1]["input"]["city"], "Madrid");
    }

    #[test]
    fn build_body_falls_back_to_empty_object_for_invalid_tool_arguments() {
        let call = ToolCall {
            id: "toolu_2".to_string(),
            name: "noop".to_string(),
            arguments: "not json".to_string(),
        };
        let messages = vec![Message::assistant_with_tools(String::new(), vec![call])];
        let body = adapter().build_body(&definition(), "claude-sonnet-4", &messages, &options(), false);

        let content = &body["messages"][0]["content"];
        assert_eq!(content.as_array().unwrap().len(), 1);
        assert_eq!(content[0]["input"], json!({}));
    }

    #[test]
    fn build_body_maps_tool_role_to_user_tool_result() {
        let mut msg = Message::tool_result("21C", "toolu_1");
        msg.tool_call_id = Some("21C".to_string());
        let body = adapter().build_body(&definition(), "claude-sonnet-4", &[msg], &options(), false);

        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"][0]["type"], "tool_result");
        assert_eq!(body["messages"][0]["content"][0]["tool_use_id"], "21C");
        assert_eq!(body["messages"][0]["content"][0]["content"], "toolu_1");
    }

    #[test]
    fn build_body_includes_stop_sequences_only_when_present() {
        let mut opts = options();
        assert!(adapter()
            .build_body(&definition(), "m", &[Message::user("hi")], &opts, false)
            .get("stop_sequences")
            .is_none());

        opts.stop = vec!["END".to_string()];
        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert_eq!(body["stop_sequences"], json!(["END"]));
    }

    #[test]
    fn build_body_serializes_tools_with_input_schema_and_choice() {
        let mut opts = options();
        opts.tools = vec![Tool {
            name: "get_weather".to_string(),
            description: "Returns the weather".to_string(),
            parameters: json!({"type": "object"}),
            builtin: None,
        }];
        opts.tool_choice = ToolChoice::Auto;

        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert_eq!(body["tools"][0]["name"], "get_weather");
        assert_eq!(body["tools"][0]["input_schema"], json!({"type": "object"}));
        assert_eq!(body["tool_choice"], json!({"type": "auto"}));

        opts.tool_choice = ToolChoice::None;
        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert_eq!(body["tool_choice"], json!({"type": "none"}));

        opts.tool_choice = ToolChoice::Required("get_weather".to_string());
        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert_eq!(body["tool_choice"], json!({"type": "tool", "name": "get_weather"}));
    }

    #[test]
    fn build_body_omits_tools_when_format_is_not_anthropic() {
        let mut def = definition();
        def.chat_overrides.tool_format = "openai".to_string();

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
    fn parse_response_extracts_text_usage_and_stop_reason() {
        let body = json!({
            "model": "claude-sonnet-4-20250514",
            "content": [{"type": "text", "text": "Hello there"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 12,
                "output_tokens": 5,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 20
            }
        });

        let resp = adapter()
            .parse_response(&definition(), "fallback", &body, Duration::from_millis(42))
            .expect("valid response");

        assert_eq!(resp.message.content, "Hello there");
        assert_eq!(resp.model, "claude-sonnet-4-20250514");
        assert_eq!(resp.finish_reason.as_deref(), Some("end_turn"));
        assert_eq!(resp.latency, Duration::from_millis(42));
        assert_eq!(resp.usage.prompt_tokens, 12);
        assert_eq!(resp.usage.completion_tokens, 5);
        assert_eq!(resp.usage.cache_read_tokens, Some(100));
        assert_eq!(resp.usage.cache_creation_tokens, Some(20));
        assert!(resp.reasoning_content.is_none());
    }

    #[test]
    fn parse_response_falls_back_to_requested_model() {
        let body = json!({"content": [{"type": "text", "text": "hi"}]});
        let resp = adapter()
            .parse_response(&definition(), "requested-model", &body, Duration::ZERO)
            .expect("valid response");

        assert_eq!(resp.model, "requested-model");
        assert_eq!(resp.usage, TokenUsage::default());
    }

    #[test]
    fn parse_response_separates_thinking_from_tool_calls() {
        let body = json!({
            "content": [
                {"type": "thinking", "thinking": "Let me check the weather."},
                {"type": "text", "text": "Calling the tool."},
                {"type": "tool_use", "id": "toolu_9", "name": "get_weather", "input": {"city": "Lima"}}
            ],
            "stop_reason": "tool_use"
        });

        let resp = adapter()
            .parse_response(&definition(), "m", &body, Duration::ZERO)
            .expect("valid response");

        assert_eq!(resp.reasoning_content.as_deref(), Some("Let me check the weather."));
        assert_eq!(resp.message.content, "Calling the tool.");

        let calls = resp.message.tool_calls.expect("tool calls present");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "toolu_9");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Lima"}"#);
    }

    #[test]
    fn parse_response_ignores_unknown_block_types() {
        let body = json!({
            "content": [
                {"type": "redacted_thinking", "data": "xyz"},
                {"type": "text", "text": "visible"}
            ]
        });

        let resp = adapter()
            .parse_response(&definition(), "m", &body, Duration::ZERO)
            .expect("valid response");
        assert_eq!(resp.message.content, "visible");
        assert!(resp.message.tool_calls.is_none());
    }

    #[test]
    fn parse_response_rejects_body_without_content() {
        let err = adapter()
            .parse_response(&definition(), "m", &json!({}), Duration::ZERO)
            .expect_err("missing content must fail");

        match err {
            ProviderError::InvalidResponse { message } => {
                assert_eq!(message, "No content in response")
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn sse_text_delta_produces_content_chunk() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#,
            Some("content_block_delta"),
            &mut state,
        );

        assert_eq!(chunks.len(), 1);
        assert!(matches!(&chunks[0], StreamChunk::Content(t) if t == "Hello"));
    }

    #[test]
    fn sse_thinking_delta_produces_reasoning_chunk() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"delta":{"type":"thinking_delta","thinking":"step one"}}"#,
            Some("content_block_delta"),
            &mut state,
        );

        assert_eq!(chunks.len(), 1);
        assert!(matches!(&chunks[0], StreamChunk::Reasoning(t) if t == "step one"));
    }

    #[test]
    fn sse_tool_use_lifecycle_streams_id_name_then_argument_deltas() {
        let mut state = sse_state();

        let chunks = collect(
            &adapter(),
            r#"{"index":1,"content_block":{"type":"tool_use","id":"toolu_5","name":"get_weather","input":{}}}"#,
            Some("content_block_start"),
            &mut state,
        );
        assert!(chunks.is_empty());

        let current = state.current_tool_call.as_ref().expect("tool call tracked");
        assert_eq!(current.index, 1);
        assert_eq!(current.id.as_deref(), Some("toolu_5"));
        assert_eq!(current.name.as_deref(), Some("get_weather"));

        let chunks = collect(
            &adapter(),
            r#"{"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}"#,
            Some("content_block_delta"),
            &mut state,
        );
        assert_eq!(chunks.len(), 1);
        match &chunks[0] {
            StreamChunk::ToolCall(delta) => {
                assert_eq!(delta.arguments_delta.as_deref(), Some(r#"{"city":"#));
                assert_eq!(delta.id.as_deref(), Some("toolu_5"));
            }
            other => panic!("unexpected chunk: {other:?}"),
        }
    }

    #[test]
    fn sse_ignores_json_delta_without_active_tool_call() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"delta":{"type":"input_json_delta","partial_json":"{}"}}"#,
            Some("content_block_delta"),
            &mut state,
        );
        assert!(chunks.is_empty());
    }

    #[test]
    fn sse_text_block_start_does_not_create_tool_call_state() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"index":0,"content_block":{"type":"text","text":""}}"#,
            Some("content_block_start"),
            &mut state,
        );
        assert!(chunks.is_empty());
        assert!(state.current_tool_call.is_none());
    }

    #[test]
    fn sse_message_delta_records_stop_reason_and_usage() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"delta":{"stop_reason":"tool_use"},"usage":{"input_tokens":30,"output_tokens":77}}"#,
            Some("message_delta"),
            &mut state,
        );

        assert!(chunks.is_empty());
        assert_eq!(state.finish_reason.as_deref(), Some("tool_use"));

        let usage = state.usage.as_ref().expect("usage recorded");
        assert_eq!(usage.prompt_tokens, 30);
        assert_eq!(usage.completion_tokens, 77);
    }

    #[test]
    fn sse_message_stop_yields_no_chunks() {
        let mut state = sse_state();
        let chunks = collect(&adapter(), r#"{"type":"message_stop"}"#, Some("message_stop"), &mut state);
        assert!(chunks.is_empty());
    }

    #[test]
    fn sse_defaults_to_message_delta_when_event_type_missing() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"delta":{"stop_reason":"end_turn"}}"#,
            None,
            &mut state,
        );
        assert!(chunks.is_empty());
        assert_eq!(state.finish_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn sse_malformed_json_is_skipped() {
        let mut state = sse_state();
        assert!(adapter()
            .parse_sse_line(&definition(), "not-json", Some("message_delta"), &mut state)
            .is_none());
    }

    #[test]
    fn sse_delta_event_without_delta_field_is_skipped() {
        let mut state = sse_state();
        assert!(adapter()
            .parse_sse_line(&definition(), r#"{"index":0}"#, Some("content_block_delta"), &mut state)
            .is_none());
    }

    #[test]
    fn finalize_stream_returns_accumulated_usage() {
        let mut state = sse_state();
        collect(
            &adapter(),
            r#"{"delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":4,"output_tokens":9}}"#,
            Some("message_delta"),
            &mut state,
        );

        let usage = adapter().finalize_stream(state).expect("usage present");
        assert_eq!(usage.prompt_tokens, 4);
        assert_eq!(usage.completion_tokens, 9);
    }

    #[test]
    fn finalize_stream_without_usage_returns_none() {
        assert!(adapter().finalize_stream(sse_state()).is_none());
    }
}
