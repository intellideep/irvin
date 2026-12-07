//! Configuration loading and validation for the Irvin engine.
//!
//! The crate centralizes every tunable knob that the engine exposes at
//! runtime. Two layers are distinguished. Runtime configuration covers
//! model downloads, logging, and OTLP export targets, and is built from
//! environment variables through `RuntimeConfig::from_env`. Subsystem
//! configuration describes the LSP pool, healer, planner, historian,
//! search index, memory store, background tasks, circuit breakers,
//! license checks, Git and GitHub integrations, prompt budgets, the
//! compression pipeline, swarm behavior, and provider retry policy, and
//! is layered through `resolve_subsystems_config` with a documented
//! precedence of constructor over workspace file over environment over
//! built-in defaults.
//!
//! Secrets are resolved through the OS keyring with an environment
//! variable fallback under the `IRVIN_` prefix. The rate limiter enforces
//! a per-user request ceiling either through Redis or through an
//! in-process token store when Redis is not reachable, so callers never
//! have to branch on which backend is active.

pub mod rate_limit;
pub mod resolve;
pub mod runtime_config;
pub mod secrets;
pub mod subsystems;
pub mod validate;

pub use rate_limit::RateLimiter;
pub use resolve::{resolve_subsystems_config, ConfigSource, ResolvedSubsystems};
pub use runtime_config::{OtlpProtocol, RuntimeConfig, RuntimeConfigBuilder};
pub use secrets::SecretsManager;
pub use subsystems::{
    BackgroundSubsystemConfig, CircuitBreakerEntryConfig, CircuitBreakerSubsystemConfig,
    GitHubSubsystemConfig, GitSubsystemConfig, HealerSubsystemConfig, HistorianSubsystemConfig,
    LicenseSubsystemConfig, LspSubsystemConfig, MemorySubsystemConfig, PipelineSubsystemConfig,
    PlannerSubsystemConfig, PromptSubsystemConfig, ProvidersSubsystemConfig,
    SandboxSubsystemConfig, SearchSubsystemConfig, SubsystemsConfig, SwarmSubsystemConfig,
};
pub use validate::ConfigValidationError;

#[cfg(test)]
mod tests {
    use super::*;

    // Smoke test for the crate's public surface. If any re-export is
    // removed or renamed, this fails at compile time rather than at the
    // first downstream use.
    #[test]
    fn public_api_surface_is_reachable() {
        let _: Option<RateLimiter> = None;
        let _: Option<ConfigSource> = None;
        let _: Option<ResolvedSubsystems> = None;
        let _: Option<RuntimeConfig> = None;
        let _: Option<RuntimeConfigBuilder> = None;
        let _: Option<OtlpProtocol> = None;
        let _: Option<SecretsManager> = None;
        let _: Option<SubsystemsConfig> = None;
        let _: Option<ConfigValidationError> = None;
    }

    #[test]
    fn default_subsystems_validate() {
        SubsystemsConfig::default()
            .validate()
            .expect("shipped defaults must validate");
    }

    #[test]
    fn resolver_falls_back_to_defaults_when_every_source_is_empty() {
        let resolved = resolve_subsystems_config(None, None, None);
        assert_eq!(resolved.source, ConfigSource::Default);
        assert_eq!(
            resolved.config.lsp.request_timeout_ms,
            SubsystemsConfig::default().lsp.request_timeout_ms
        );
    }

    #[test]
    fn resolver_prefers_constructor_over_every_other_source() {
        let mut ctor = SubsystemsConfig::default();
        ctor.lsp.request_timeout_ms = 111;
        let mut ws = SubsystemsConfig::default();
        ws.lsp.request_timeout_ms = 222;
        let mut env = SubsystemsConfig::default();
        env.lsp.request_timeout_ms = 333;

        let resolved = resolve_subsystems_config(Some(ctor), Some(ws), Some(env));
        assert_eq!(resolved.config.lsp.request_timeout_ms, 111);
        assert_eq!(resolved.source, ConfigSource::Constructor);
    }

    #[test]
    fn runtime_config_builder_round_trips_through_validation() {
        let cfg = RuntimeConfig::builder()
            .log_level("debug")
            .log_format("json")
            .build()
            .expect("builder must accept well-formed input");
        assert_eq!(cfg.log_level, "debug");
        assert_eq!(cfg.log_format, "json");
    }
}
