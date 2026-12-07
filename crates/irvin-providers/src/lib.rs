//! LLM provider implementations with dynamic catalog-based configuration.
//!
//! This crate provides a unified interface for working with multiple LLM
//! backends including OpenAI, Anthropic, DeepSeek, Qwen, Gemini, OpenRouter
//! and Ollama. It handles dynamic provider configuration, intelligent routing
//! based on task complexity and cost, automatic retries with circuit breaker
//! protection, and precise token accounting per agent.
//!
//! The architecture relies on a central provider catalog that defines the wire
//! protocols, authentication methods and model capabilities for each backend.
//! Protocol adapters translate the unified chat interface into the specific
//! JSON shapes expected by each provider, while the smart router scores
//! candidates on latency, cost and capability to pick the optimal backend for
//! every request. Resilience is enforced through a wrapper that combines
//! exponential backoff with a circuit breaker, ensuring that transient
//! failures do not cascade. The accounting layer intercepts every response
//! to track prompt, completion and cache tokens, giving operators full
//! visibility into spend.


/// Provider catalog for dynamic provider configuration.
pub mod catalog;
/// Protocol adapters for different LLM API families.
pub mod adapters;
/// Generic provider that works with any catalog-defined provider.
pub mod generic_provider;
/// LLM provider configuration and environment-based setup.
pub mod config;
pub mod proxy;
pub mod security;
pub mod traits;
pub mod registry;
/// Circuit-breaker-protected LLM provider with automatic retry.
pub mod resilient_provider;
pub mod complexity;
/// Intelligent multi-provider routing with cost/latency optimization.
pub mod smart_router;
pub mod feedback;
/// Provider family classification and cross-family judge selection.
pub mod provider_family;

// Re-exports
pub use catalog::ProviderCatalog;
pub use config::ProviderConfig;
pub use proxy::{ProxyManager, ProxyConfig, GlobalProxyConfig};
pub use security::KeyManager;
pub use traits::{
    ChatOptions, ChatResponse, ChatStream, LLMProvider, Message, ProviderError, Role,
    StreamChunk, Tool, ToolCall, ToolChoice, TokenUsage, ModelInfo,
};
pub use registry::{MultiProviderRegistry, ProviderCost, RegisteredProvider};
pub use resilient_provider::ResilientLlmProvider;
pub use complexity::ComplexityClassifier;
pub use complexity::TaskComplexity;
pub use smart_router::{JudgeVerdict, SmartRouter};
pub use feedback::{FeedbackCollector, RoutingFeedback};
pub use generic_provider::GenericProvider;
pub use token_accounting::{AccountingProvider, TokenUsageSnapshot};

/// Token accounting wrapper for tracking per-agent usage.
pub mod token_accounting;
