//! Gemini protocol adapter.
//!
//! This adapter translates the internal chat representation into the Google
//! Gemini generateContent wire format. Conversations are mapped onto the
//! contents array with user and model roles, system messages are lifted into
//! the dedicated systemInstruction field unless the provider definition asks
//! for them to remain inline, and tool interactions use functionCall and
//! functionResponse parts following the Gemini function calling convention.
//!
//! Authentication is applied as a query parameter, matching the Gemini
//! developer API key scheme. The request body carries model and stream keys
//! that the HTTP layer uses to build the endpoint path, since Gemini selects
//! the model through the URL and streaming through the streamGenerateContent
//! endpoint rather than through body fields.
//!
//! Streaming consumes server-sent events where each chunk is a complete
//! GenerateContentResponse holding a portion of the output text, optionally
//! with functionCall parts and a finishReason. Token accounting is read from
//! usageMetadata, including cachedContentTokenCount, which reflects the
//! automatic implicit prompt caching that Gemini applies to repeated prefixes.

use super::{ProtocolAdapter, SseState};
use crate::catalog::{AuthConfig, ProviderDefinition};
use crate::traits::{
    ChatOptions, ChatResponse, Message, ProviderError, ProviderResult, Role, StreamChunk,
    TokenUsage, Tool, ToolCall, ToolCallDelta,
};
use serde_json::{json, Value};
use std::time::Duration;

/// Protocol adapter for the Google Gemini API.
#[derive(Debug)]
pub struct GeminiAdapter;

impl GeminiAdapter {
    /// Converts internal tool definitions into Gemini functionDeclarations,
    /// where the JSON Schema is carried under the parameters key.
    fn serialize_tools(tools: &[Tool]) -> Value {
        tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect()
    }

    /// Concatenates every text part of a candidate into a single string.
    fn extract_text(candidate: &Value) -> String {
        candidate
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
            .map(|parts| {
                parts
                    .iter()
                    .filter_map(|part| part.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
    }

    /// Reads token accounting from a usageMetadata object, including the
    /// implicit prompt caching counter when present.
    fn parse_usage(value: &Value) -> TokenUsage {
        let prompt_tokens = value
            .get("promptTokenCount")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let completion_tokens = value
            .get("candidatesTokenCount")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let mut usage = TokenUsage::new(prompt_tokens, completion_tokens);
        usage.cache_read_tokens = value
            .get("cachedContentTokenCount")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        usage
    }

    /// Generates a synthetic identifier for a tool call, since Gemini does not
    /// assign ids to functionCall parts.
    fn new_tool_call_id() -> String {
        uuid::Uuid::new_v4().to_string()
    }
}

#[async_trait::async_trait]
impl ProtocolAdapter for GeminiAdapter {
    fn kind(&self) -> &'static str {
        "gemini"
    }

    fn build_body(
        &self,
        def: &ProviderDefinition,
        _model: &str,
        messages: &[Message],
        opts: &ChatOptions,
        _stream: bool,
    ) -> Value {
        let mut contents = Vec::new();
        let mut system_instruction = None;

        for msg in messages {
            match msg.role {
                Role::System => {
                    if def.chat_overrides.system_as_message {
                        contents.push(json!({
                            "role": "system",
                            "parts": [{"text": msg.content}],
                        }));
                    } else {
                        system_instruction = Some(json!({
                            "parts": [{"text": msg.content}],
                        }));
                    }
                }
                Role::User => {
                    contents.push(json!({
                        "role": "user",
                        "parts": [{"text": msg.content}],
                    }));
                }
                Role::Assistant => {
                    let mut parts = Vec::new();

                    if !msg.content.is_empty() {
                        parts.push(json!({"text": msg.content}));
                    }

                    if let Some(ref tool_calls) = msg.tool_calls {
                        for tc in tool_calls {
                            parts.push(json!({
                                "functionCall": {
                                    "name": tc.name,
                                    "args": serde_json::from_str::<Value>(&tc.arguments)
                                        .unwrap_or(json!({})),
                                }
                            }));
                        }
                    }

                    contents.push(json!({
                        "role": "model",
                        "parts": parts,
                    }));
                }
                Role::Tool => {
                    let mut response_obj = serde_json::Map::new();
                    response_obj.insert("name".to_string(), json!(msg.name.as_deref().unwrap_or("unknown")));
                    response_obj.insert("response".to_string(), json!({"result": msg.content}));
                    if let Some(ref id) = msg.tool_call_id {
                        response_obj.insert("id".to_string(), json!(id));
                    }
                    contents.push(json!({
                        "role": "function",
                        "parts": [{
                            "functionResponse": response_obj,
                        }],
                    }));
                }
            }
        }

        let mut body = json!({ "contents": contents });

        if let Some(sys) = system_instruction {
            body["systemInstruction"] = sys;
        }

        let mut generation_config = json!({
            "temperature": opts.temperature,
            "topP": opts.top_p,
        });

        if let Some(max_tokens) = opts.max_tokens {
            generation_config["maxOutputTokens"] = json!(max_tokens);
        }

        if !opts.stop.is_empty() {
            generation_config["stopSequences"] = json!(&opts.stop);
        }

        body["generationConfig"] = generation_config;

        if !opts.tools.is_empty() && def.chat_overrides.tool_format == "gemini" {
            body["tools"] = json!([{
                "functionDeclarations": Self::serialize_tools(&opts.tools),
            }]);
        }

        if let Some(thinking_budget) = opts.thinking_budget_tokens {
            body["thinkingConfig"] = json!({
                "thinkingBudget": thinking_budget,
            });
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
            AuthConfig::QueryParam { param_name, .. } => match api_key {
                Some(key) => req.query(&[(param_name, key)]),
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
        let candidate = body
            .get("candidates")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| ProviderError::InvalidResponse {
                message: "No candidates in response".to_string(),
            })?;

        let content = Self::extract_text(candidate);

        let tool_calls: Vec<ToolCall> = candidate
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
            .map(|parts| {
                parts
                    .iter()
                    .filter_map(|part| {
                        let fc = part.get("functionCall")?;
                        Some(ToolCall {
                            id: Self::new_tool_call_id(),
                            name: fc.get("name")?.as_str()?.to_string(),
                            arguments: fc
                                .get("args")
                                .map(|a| a.to_string())
                                .unwrap_or_else(|| "{}".to_string()),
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
            .get("usageMetadata")
            .map(Self::parse_usage)
            .unwrap_or_default();

        let finish_reason = candidate
            .get("finishReason")
            .and_then(|f| f.as_str())
            .map(String::from);

        Ok(ChatResponse {
            message,
            usage,
            model: body
                .get("modelVersion")
                .and_then(|m| m.as_str())
                .unwrap_or(model)
                .to_string(),
            finish_reason,
            latency,
            metadata: Default::default(),
            reasoning_content: None,
        })
    }

    fn parse_sse_line(
        &self,
        _def: &ProviderDefinition,
        data: &str,
        _event_type: Option<&str>,
        state: &mut SseState,
    ) -> Option<ProviderResult<Vec<StreamChunk>>> {
        let value: Value = serde_json::from_str(data).ok()?;

        let mut chunks = Vec::new();

        if let Some(candidate) = value
            .get("candidates")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        {
            let content = Self::extract_text(candidate);
            if !content.is_empty() {
                chunks.push(StreamChunk::Content(content));
            }

            let parts = candidate
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(|p| p.as_array());

            for part in parts.into_iter().flatten() {
                if let Some(fc) = part.get("functionCall") {
                    let name = fc.get("name")?.as_str()?.to_string();
                    let args = fc.get("args")?.to_string();

                    let delta = ToolCallDelta {
                        index: 0,
                        id: Some(Self::new_tool_call_id()),
                        name: Some(name),
                        arguments_delta: Some(args),
                    };
                    state.current_tool_call = Some(delta.clone());
                    chunks.push(StreamChunk::ToolCall(delta));
                }
            }

            if let Some(finish_reason) = candidate.get("finishReason").and_then(|f| f.as_str()) {
                state.finish_reason = Some(finish_reason.to_string());
            }
        }

        if let Some(usage) = value.get("usageMetadata") {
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
    use crate::traits::Tool;
    use std::time::Duration;

    fn adapter() -> GeminiAdapter {
        GeminiAdapter
    }

    fn definition() -> ProviderDefinition {
        let mut def = ProviderDefinition::default();
        def.chat_overrides.tool_format = "gemini".to_string();
        def
    }

    fn options() -> ChatOptions {
        ChatOptions::default()
    }

    fn sse_state() -> SseState {
        SseState::default()
    }

    fn collect(
        adapter: &GeminiAdapter,
        data: &str,
        state: &mut SseState,
    ) -> Vec<StreamChunk> {
        adapter
            .parse_sse_line(&definition(), data, None, state)
            .expect("event should parse")
            .expect("event should not produce an error")
    }

    #[test]
    fn kind_identifies_gemini_protocol() {
        assert_eq!(adapter().kind(), "gemini");
    }

    #[test]
    fn build_body_maps_user_message_into_contents() {
        let body = adapter().build_body(
            &definition(),
            "gemini-2.5-flash",
            &[Message::user("hello")],
            &options(),
            false,
        );

        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(body["contents"][0]["parts"][0]["text"], "hello");
        assert!(body.get("systemInstruction").is_none());
    }

    #[test]
    fn build_body_lifts_system_message_into_system_instruction() {
        let messages = vec![Message::system("be brief"), Message::user("hi")];
        let body = adapter().build_body(&definition(), "gemini-2.5-flash", &messages, &options(), false);

        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "be brief");
        assert_eq!(body["contents"].as_array().unwrap().len(), 1);
        assert_eq!(body["contents"][0]["role"], "user");
    }

    #[test]
    fn build_body_keeps_system_inline_when_override_enabled() {
        let mut def = definition();
        def.chat_overrides.system_as_message = true;

        let messages = vec![Message::system("be brief"), Message::user("hi")];
        let body = adapter().build_body(&def, "gemini-2.5-flash", &messages, &options(), false);

        assert!(body.get("systemInstruction").is_none());
        assert_eq!(body["contents"][0]["role"], "system");
        assert_eq!(body["contents"][0]["parts"][0]["text"], "be brief");
    }

    #[test]
    fn build_body_maps_assistant_to_model_role_with_function_call_parts() {
        let call = ToolCall {
            id: "local-1".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Madrid"}"#.to_string(),
        };
        let messages = vec![Message::assistant_with_tools("checking".to_string(), vec![call])];
        let body = adapter().build_body(&definition(), "m", &messages, &options(), false);

        let parts = &body["contents"][0]["parts"];
        assert_eq!(body["contents"][0]["role"], "model");
        assert_eq!(parts[0]["text"], "checking");
        assert_eq!(parts[1]["functionCall"]["name"], "get_weather");
        assert_eq!(parts[1]["functionCall"]["args"]["city"], "Madrid");
    }

    #[test]
    fn build_body_falls_back_to_empty_args_for_invalid_tool_arguments() {
        let call = ToolCall {
            id: "local-2".to_string(),
            name: "noop".to_string(),
            arguments: "not json".to_string(),
        };
        let messages = vec![Message::assistant_with_tools(String::new(), vec![call])];
        let body = adapter().build_body(&definition(), "m", &messages, &options(), false);

        let parts = &body["contents"][0]["parts"];
        assert_eq!(parts.as_array().unwrap().len(), 1);
        assert_eq!(parts[0]["functionCall"]["args"], json!({}));
    }

    #[test]
    fn build_body_maps_tool_role_to_function_response() {
        let mut msg = Message::tool_result("21C", "call-1");
        msg.name = Some("get_weather".to_string());
        let body = adapter().build_body(&definition(), "m", &[msg], &options(), false);

        assert_eq!(body["contents"][0]["role"], "function");
        let response = &body["contents"][0]["parts"][0]["functionResponse"];
        assert_eq!(response["name"], "get_weather");
        assert_eq!(response["response"]["result"], "call-1");
    }

    #[test]
    fn build_body_defaults_unknown_tool_name() {
        let msg = Message::tool_result("result", "call-1");
        let body = adapter().build_body(&definition(), "m", &[msg], &options(), false);

        let response = &body["contents"][0]["parts"][0]["functionResponse"];
        assert_eq!(response["name"], "unknown");
    }

    #[test]
    fn build_body_sets_generation_config_fields() {
        let mut opts = options();
        opts.max_tokens = Some(256);
        opts.stop = vec!["END".to_string(), "STOP".to_string()];

        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, true);
        let config = &body["generationConfig"];

        assert_eq!(config["maxOutputTokens"], 256);
        assert_eq!(config["stopSequences"], json!(["END", "STOP"]));
    }

    #[test]
    fn build_body_omits_optional_generation_config_fields() {
        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &options(), false);
        let config = &body["generationConfig"];

        assert!(config.get("maxOutputTokens").is_none());
        assert!(config.get("stopSequences").is_none());
        assert!(body.get("thinkingConfig").is_none());
    }

    #[test]
    fn build_body_serializes_tools_as_function_declarations() {
        let mut opts = options();
        opts.tools = vec![Tool {
            name: "get_weather".to_string(),
            description: "Returns the weather".to_string(),
            parameters: json!({"type": "object"}),
            builtin: None,
        }];

        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        let declaration = &body["tools"][0]["functionDeclarations"][0];

        assert_eq!(declaration["name"], "get_weather");
        assert_eq!(declaration["description"], "Returns the weather");
        assert_eq!(declaration["parameters"], json!({"type": "object"}));
    }

    #[test]
    fn build_body_omits_tools_when_format_is_not_gemini() {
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
    }

    #[test]
    fn build_body_includes_thinking_budget_when_requested() {
        let mut opts = options();
        opts.thinking_budget_tokens = Some(2048);

        let body = adapter().build_body(&definition(), "m", &[Message::user("hi")], &opts, false);
        assert_eq!(body["thinkingConfig"]["thinkingBudget"], 2048);
    }

    #[test]
    fn parse_response_joins_text_parts_and_reads_usage() {
        let body = json!({
            "modelVersion": "gemini-2.5-flash",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{"text": "Hello "}, {"text": "world"}]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 4,
                "cachedContentTokenCount": 64
            }
        });

        let resp = adapter()
            .parse_response(&definition(), "fallback", &body, Duration::from_millis(15))
            .expect("valid response");

        assert_eq!(resp.message.content, "Hello world");
        assert_eq!(resp.model, "gemini-2.5-flash");
        assert_eq!(resp.finish_reason.as_deref(), Some("STOP"));
        assert_eq!(resp.latency, Duration::from_millis(15));
        assert_eq!(resp.usage.prompt_tokens, 10);
        assert_eq!(resp.usage.completion_tokens, 4);
        assert_eq!(resp.usage.cache_read_tokens, Some(64));
    }

    #[test]
    fn parse_response_falls_back_to_requested_model() {
        let body = json!({
            "candidates": [{"content": {"parts": [{"text": "hi"}]}}]
        });
        let resp = adapter()
            .parse_response(&definition(), "requested-model", &body, Duration::ZERO)
            .expect("valid response");

        assert_eq!(resp.model, "requested-model");
        assert_eq!(resp.usage, TokenUsage::default());
        assert!(resp.finish_reason.is_none());
    }

    #[test]
    fn parse_response_extracts_function_calls_with_synthetic_ids() {
        let body = json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "Calling the tool."},
                        {"functionCall": {"name": "get_weather", "args": {"city": "Lima"}}},
                        {"functionCall": {"name": "get_time"}}
                    ]
                },
                "finishReason": "STOP"
            }]
        });

        let resp = adapter()
            .parse_response(&definition(), "m", &body, Duration::ZERO)
            .expect("valid response");

        assert_eq!(resp.message.content, "Calling the tool.");
        let calls = resp.message.tool_calls.expect("tool calls present");
        assert_eq!(calls.len(), 2);

        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Lima"}"#);
        assert!(!calls[0].id.is_empty());
        assert_ne!(calls[0].id, calls[1].id);

        assert_eq!(calls[1].name, "get_time");
        assert_eq!(calls[1].arguments, "{}");
    }

    #[test]
    fn parse_response_ignores_function_calls_without_name() {
        let body = json!({
            "candidates": [{
                "content": {"parts": [{"functionCall": {"args": {}}}]}
            }]
        });

        let resp = adapter()
            .parse_response(&definition(), "m", &body, Duration::ZERO)
            .expect("valid response");
        assert!(resp.message.tool_calls.is_none());
        assert_eq!(resp.message.content, "");
    }

    #[test]
    fn parse_response_rejects_body_without_candidates() {
        for body in [json!({}), json!({"candidates": []})] {
            let err = adapter()
                .parse_response(&definition(), "m", &body, Duration::ZERO)
                .expect_err("missing candidates must fail");

            match err {
                ProviderError::InvalidResponse { message } => {
                    assert_eq!(message, "No candidates in response")
                }
                other => panic!("unexpected error variant: {other:?}"),
            }
        }
    }

    #[test]
    fn sse_text_chunk_produces_content_stream() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"candidates":[{"content":{"parts":[{"text":"Hello"}]},"finishReason":"STOP"}]}"#,
            &mut state,
        );

        assert_eq!(chunks.len(), 1);
        assert!(matches!(&chunks[0], StreamChunk::Content(t) if t == "Hello"));
        assert_eq!(state.finish_reason.as_deref(), Some("STOP"));
    }

    #[test]
    fn sse_joins_multiple_text_parts_in_single_chunk() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"candidates":[{"content":{"parts":[{"text":"a"},{"text":"b"}]}}]}"#,
            &mut state,
        );

        assert_eq!(chunks.len(), 1);
        assert!(matches!(&chunks[0], StreamChunk::Content(t) if t == "ab"));
    }

    #[test]
    fn sse_function_call_produces_tool_call_chunk_with_id() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"get_weather","args":{"city":"Lima"}}}]}}]}"#,
            &mut state,
        );

        assert_eq!(chunks.len(), 1);
        match &chunks[0] {
            StreamChunk::ToolCall(delta) => {
                assert_eq!(delta.index, 0);
                assert_eq!(delta.name.as_deref(), Some("get_weather"));
                assert_eq!(delta.arguments_delta.as_deref(), Some(r#"{"city":"Lima"}"#));
                assert!(delta.id.as_ref().is_some_and(|id| !id.is_empty()));
            }
            other => panic!("unexpected chunk: {other:?}"),
        }

        let tracked = state.current_tool_call.as_ref().expect("tool call tracked");
        assert_eq!(tracked.name.as_deref(), Some("get_weather"));
    }

    #[test]
    fn sse_records_usage_metadata() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"candidates":[{"content":{"parts":[{"text":"done"}]}}],"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":3,"cachedContentTokenCount":100}}"#,
            &mut state,
        );

        assert_eq!(chunks.len(), 1);
        let usage = state.usage.as_ref().expect("usage recorded");
        assert_eq!(usage.prompt_tokens, 8);
        assert_eq!(usage.completion_tokens, 3);
        assert_eq!(usage.cache_read_tokens, Some(100));
    }

    #[test]
    fn sse_usage_only_event_produces_no_chunks() {
        let mut state = sse_state();
        let chunks = collect(
            &adapter(),
            r#"{"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":3}}"#,
            &mut state,
        );

        assert!(chunks.is_empty());
        assert!(state.usage.is_some());
    }

    #[test]
    fn sse_empty_candidate_yields_no_chunks() {
        let mut state = sse_state();
        let chunks = collect(&adapter(), r#"{"candidates":[]}"#, &mut state);
        assert!(chunks.is_empty());
        assert!(state.finish_reason.is_none());
    }

    #[test]
    fn sse_malformed_json_is_skipped() {
        let mut state = sse_state();
        assert!(adapter()
            .parse_sse_line(&definition(), "not-json", None, &mut state)
            .is_none());
    }

    #[test]
    fn finalize_stream_returns_accumulated_usage() {
        let mut state = sse_state();
        collect(
            &adapter(),
            r#"{"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":9}}"#,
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
