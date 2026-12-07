//! Protocol adapters for different LLM API families.
//!
//! This module implements the protocol adapter trait for each supported
//! API family, handling the specific request and response formats required
//! by different providers. It acts as a translation layer between the
//! generic internal representation of messages and the specific JSON
//! payloads expected by external services.

use crate::catalog::{ProviderDefinition, ProtocolKind};
use crate::traits::{ChatOptions, ChatResponse, Message, ProviderResult, StreamChunk, TokenUsage};
use std::sync::Arc;
use std::time::Duration;

/// Maintains the state of a server-sent events stream across multiple chunks.
///
/// As streaming responses arrive piece by piece, this structure accumulates
/// token usage metrics, tracks the ongoing construction of tool calls, and
/// stores the final termination reason provided by the server.
#[derive(Default, Debug)]
pub struct SseState {
    /// Accumulated token usage information extracted from the stream.
    pub usage: Option<TokenUsage>,

    /// The tool call currently being assembled from incremental delta chunks.
    pub current_tool_call: Option<crate::traits::ToolCallDelta>,

    /// The termination reason supplied by the provider when the stream concludes.
    pub finish_reason: Option<String>,
}

/// Defines the translation contract for a specific LLM protocol family.
///
/// Implementations of this trait are responsible for converting generic
/// chat options and message histories into provider-specific JSON bodies,
/// applying the correct authentication mechanisms, and parsing both standard
/// and streaming responses back into the unified internal format.
#[async_trait::async_trait]
pub trait ProtocolAdapter: Send + Sync + std::fmt::Debug {
    /// Returns a static string identifier representing the protocol family.
    fn kind(&self) -> &'static str;

    /// Constructs the JSON request body for a chat completion call.
    fn build_body(
        &self,
        def: &ProviderDefinition,
        model: &str,
        messages: &[Message],
        opts: &ChatOptions,
        stream: bool,
    ) -> serde_json::Value;

    /// Injects the necessary authentication headers or query parameters into the request.
    fn apply_auth(
        &self,
        req: reqwest::RequestBuilder,
        def: &ProviderDefinition,
        api_key: Option<&str>,
    ) -> reqwest::RequestBuilder;

    /// Transforms a complete JSON response body into a unified chat response structure.
    fn parse_response(
        &self,
        def: &ProviderDefinition,
        model: &str,
        body: &serde_json::Value,
        latency: Duration,
    ) -> ProviderResult<ChatResponse>;

    /// Processes a single line from a server-sent events stream.
    ///
    /// Returns a vector of parsed stream chunks if the line contains actionable data,
    /// or none if the line should be ignored. Errors during parsing are propagated
    /// to the caller.
    fn parse_sse_line(
        &self,
        def: &ProviderDefinition,
        data: &str,
        event_type: Option<&str>,
        state: &mut SseState,
    ) -> Option<ProviderResult<Vec<StreamChunk>>>;

    /// Concludes the streaming session and extracts any final aggregated metrics.
    fn finalize_stream(&self, state: SseState) -> Option<TokenUsage>;
}

mod anthropic;
mod custom;
mod gemini;
mod openai_compatible;

pub use anthropic::AnthropicAdapter;
pub use custom::CustomAdapter;
pub use gemini::GeminiAdapter;
pub use openai_compatible::OpenAiCompatibleAdapter;

/// Resolves the correct protocol adapter instance for a given provider definition.
///
/// This factory function inspects the protocol kind declared in the provider
/// configuration and returns a thread-safe reference to the corresponding
/// adapter implementation.
pub fn get_adapter(def: &ProviderDefinition) -> Arc<dyn ProtocolAdapter> {
    match def.protocol {
        ProtocolKind::OpenAiCompatible => Arc::new(OpenAiCompatibleAdapter),
        ProtocolKind::Anthropic => Arc::new(AnthropicAdapter),
        ProtocolKind::Gemini => Arc::new(GeminiAdapter),
        ProtocolKind::Custom => Arc::new(CustomAdapter),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{AuthConfig, ChatOverrides, ProviderDefinition, ProtocolKind};
    use std::collections::HashMap;

    fn mock_definition(protocol: ProtocolKind) -> ProviderDefinition {
        ProviderDefinition {
            id: "test-provider".to_string(),
            name: "Test Provider".to_string(),
            protocol,
            enabled: true,
            priority: 100,
            base_url: "https://api.example.com".to_string(),
            base_url_env: None,
            endpoint_path: "/v1/chat/completions".to_string(),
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
        }
    }

    #[test]
    fn resolves_openai_compatible_adapter() {
        let def = mock_definition(ProtocolKind::OpenAiCompatible);
        let adapter = get_adapter(&def);
        assert_eq!(adapter.kind(), "openai");
    }

    #[test]
    fn resolves_anthropic_adapter() {
        let def = mock_definition(ProtocolKind::Anthropic);
        let adapter = get_adapter(&def);
        assert_eq!(adapter.kind(), "anthropic");
    }

    #[test]
    fn resolves_gemini_adapter() {
        let def = mock_definition(ProtocolKind::Gemini);
        let adapter = get_adapter(&def);
        assert_eq!(adapter.kind(), "gemini");
    }

    #[test]
    fn resolves_custom_adapter() {
        let def = mock_definition(ProtocolKind::Custom);
        let adapter = get_adapter(&def);
        assert_eq!(adapter.kind(), "custom");
    }
}
