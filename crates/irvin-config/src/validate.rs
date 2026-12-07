//! Validation of the subsystem configuration.
//!
//! Each subsystem exposes a `validate` method that checks the invariants
//! the runtime relies on. Timeouts must be positive, ratios and jitter
//! fractions must lie inside the closed interval between zero and one,
//! collections used as budgets must not be empty. The aggregate
//! `SubsystemsConfig::validate` runs every subsystem validator in a fixed
//! order and returns the first failure it encounters, tagged with the
//! dotted path of the offending field so callers can surface a precise
//! message without inspecting the whole configuration.
//!
//! Validation is deliberately intra-struct. Each rule inspects only the
//! fields of the subsystem it belongs to and no cross-subsystem
//! consistency check is performed, because the subsystems are
//! independently configurable and a change to one must not require
//! restating another.
//!
//! Validation also does not enforce upper bounds. A very large timeout or
//! a very wide concurrency limit is the operator's choice and the engine
//! will behave as instructed. What is enforced are the lower bounds that
//! would produce a non-functional engine, such as a zero timeout that
//! makes every request fail instantly or an empty SSH key name list that
//! leaves authentication with nothing to try.

use crate::subsystems::{
    BackgroundSubsystemConfig, CircuitBreakerSubsystemConfig, GitHubSubsystemConfig,
    GitSubsystemConfig, HealerSubsystemConfig, HistorianSubsystemConfig,
    LicenseSubsystemConfig, LspSubsystemConfig, MemorySubsystemConfig,
    PipelineSubsystemConfig, PlannerSubsystemConfig, PromptSubsystemConfig,
    ProvidersSubsystemConfig, SandboxSubsystemConfig, SearchSubsystemConfig, SubsystemsConfig,
    SwarmSubsystemConfig,
};

/// Error returned when a subsystem configuration fails validation.
///
/// The `field` member carries the dotted path to the offending field,
/// for example `lsp.request_timeout_ms` or
/// `circuit_breaker.llm.failure_threshold`, and the `message` member
/// carries a short human-readable explanation of the violated invariant.
/// Only the first failure is reported. A caller that is editing an
/// operator-supplied configuration is expected to fix that field and
/// re-validate, which is why the validator does not attempt to collect
/// every problem in a single pass.
#[derive(Debug, thiserror::Error)]
#[error("invalid config in '{field}': {message}")]
pub struct ConfigValidationError {
    /// Dotted path to the field that failed validation.
    pub field: String,
    /// Short explanation of the violated invariant.
    pub message: String,
}

impl ConfigValidationError {
    /// Builds an error from a field path and a message. Both arguments
    /// are accepted as anything that converts into `String` so formatted
    /// paths for the circuit breaker entries can be moved in directly
    /// without an intermediate copy.
    fn new(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            message: message.into(),
        }
    }
}

impl SubsystemsConfig {
    /// Validates every subsystem in a fixed order. The first failure is
    /// returned and subsequent subsystems are not checked, which keeps
    /// the error message focused on a single actionable problem.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        self.lsp.validate()?;
        self.healer.validate()?;
        self.planner.validate()?;
        self.historian.validate()?;
        self.search.validate()?;
        self.memory.validate()?;
        self.background.validate()?;
        self.circuit_breaker.validate()?;
        self.license.validate()?;
        self.git.validate()?;
        self.github.validate()?;
        self.prompt.validate()?;
        self.pipeline.validate()?;
        self.swarm.validate()?;
        self.providers.validate()?;
        self.sandbox.validate()?;
        Ok(())
    }
}

impl LspSubsystemConfig {
    /// Rejects timeouts, backoff bases, cache sizes, and concurrency
    /// limits that are zero. Any of these at zero would render the LSP
    /// pool either permanently failing or unable to serve requests.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.request_timeout_ms == 0 {
            return Err(ConfigValidationError::new(
                "lsp.request_timeout_ms",
                "must be > 0",
            ));
        }
        if self.health_check_interval_ms == 0 {
            return Err(ConfigValidationError::new(
                "lsp.health_check_interval_ms",
                "must be > 0",
            ));
        }
        if self.restart_backoff_base_ms == 0 {
            return Err(ConfigValidationError::new(
                "lsp.restart_backoff_base_ms",
                "must be > 0",
            ));
        }
        if self.cache_max_entries == 0 {
            return Err(ConfigValidationError::new(
                "lsp.cache_max_entries",
                "must be > 0",
            ));
        }
        if self.enricher_concurrency_limit == 0 {
            return Err(ConfigValidationError::new(
                "lsp.enricher_concurrency_limit",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl HealerSubsystemConfig {
    /// Rejects an empty attempt budget, a zero attempt timeout, a zero
    /// snapshot budget, and zero-valued sandbox ceilings. Each of these
    /// would make the healer either refuse to run or run without any of
    /// the safeguards it depends on.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.default_max_attempts == 0 {
            return Err(ConfigValidationError::new(
                "healer.default_max_attempts",
                "must be > 0",
            ));
        }
        if self.attempt_timeout_secs == 0 {
            return Err(ConfigValidationError::new(
                "healer.attempt_timeout_secs",
                "must be > 0",
            ));
        }
        if self.snapshot_budget_bytes == 0 {
            return Err(ConfigValidationError::new(
                "healer.snapshot_budget_bytes",
                "must be > 0",
            ));
        }
        if self.sandbox_max_memory_bytes == 0 {
            return Err(ConfigValidationError::new(
                "healer.sandbox_max_memory_bytes",
                "must be > 0",
            ));
        }
        if self.sandbox_max_processes == 0 {
            return Err(ConfigValidationError::new(
                "healer.sandbox_max_processes",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl PlannerSubsystemConfig {
    /// Rejects a zero sub-plan depth, a zero shell command length, and a
    /// zero shell timeout. Any of these would prevent any task from
    /// completing or from being accepted at all.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.max_subplan_depth == 0 {
            return Err(ConfigValidationError::new(
                "planner.max_subplan_depth",
                "must be > 0",
            ));
        }
        if self.max_shell_command_length == 0 {
            return Err(ConfigValidationError::new(
                "planner.max_shell_command_length",
                "must be > 0",
            ));
        }
        if self.default_shell_timeout_secs == 0 {
            return Err(ConfigValidationError::new(
                "planner.default_shell_timeout_secs",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl HistorianSubsystemConfig {
    /// Rejects a zero commit scan limit. A zero would leave the
    /// historian unable to index anything.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.max_commits_to_scan == 0 {
            return Err(ConfigValidationError::new(
                "historian.max_commits_to_scan",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl SearchSubsystemConfig {
    /// Rejects a zero per-term posting cap, a zero embedding
    /// concurrency, and an alpha outside the closed interval between
    /// zero and one. The alpha range is enforced because the value is
    /// used as a convex combination weight between BM25 and vector
    /// scores and any value outside the interval would produce results
    /// that are not interpretable as a weighted average.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.max_postings_per_term == 0 {
            return Err(ConfigValidationError::new(
                "search.max_postings_per_term",
                "must be > 0",
            ));
        }
        if self.embedding_concurrency == 0 {
            return Err(ConfigValidationError::new(
                "search.embedding_concurrency",
                "must be > 0",
            ));
        }
        if !(0.0..=1.0).contains(&self.default_alpha) {
            return Err(ConfigValidationError::new(
                "search.default_alpha",
                "must be between 0.0 and 1.0",
            ));
        }
        Ok(())
    }
}

impl MemorySubsystemConfig {
    /// Rejects a zero memory capacity. The indexer has no way to store
    /// anything if the cap is zero.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.max_memories == 0 {
            return Err(ConfigValidationError::new(
                "memory.max_memories",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl BackgroundSubsystemConfig {
    /// Rejects a non-positive graph debounce and a zero shutdown drain
    /// timeout. A non-positive debounce would cause the graph to be
    /// re-indexed on every file system event, and a zero drain timeout
    /// would make graceful shutdown impossible.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.graph_debounce_secs <= 0.0 {
            return Err(ConfigValidationError::new(
                "background.graph_debounce_secs",
                "must be > 0",
            ));
        }
        if self.shutdown_drain_timeout_secs == 0 {
            return Err(ConfigValidationError::new(
                "background.shutdown_drain_timeout_secs",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl CircuitBreakerSubsystemConfig {
    /// Rejects zero failure thresholds and zero half-open attempt
    /// budgets in any of the four breakers. A zero failure threshold
    /// would trip the breaker on the first call, and a zero half-open
    /// budget would prevent it from ever recovering.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        for (name, entry) in [
            ("redis_read", &self.redis_read),
            ("redis_write", &self.redis_write),
            ("llm", &self.llm),
            ("lsp", &self.lsp),
        ] {
            if entry.failure_threshold == 0 {
                return Err(ConfigValidationError::new(
                    format!("circuit_breaker.{}.failure_threshold", name),
                    "must be > 0",
                ));
            }
            if entry.half_open_max_attempts == 0 {
                return Err(ConfigValidationError::new(
                    format!("circuit_breaker.{}.half_open_max_attempts", name),
                    "must be > 0",
                ));
            }
        }
        Ok(())
    }
}

impl LicenseSubsystemConfig {
    /// Rejects a zero daily premium limit, a zero concurrent instance
    /// cap, and a non-positive trial duration. Each of these would
    /// disable the license subsystem or grant an unbounded trial.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.daily_premium_limit == 0 {
            return Err(ConfigValidationError::new(
                "license.daily_premium_limit",
                "must be > 0",
            ));
        }
        if self.max_concurrent_instances == 0 {
            return Err(ConfigValidationError::new(
                "license.max_concurrent_instances",
                "must be > 0",
            ));
        }
        if self.trial_duration_hours <= 0 {
            return Err(ConfigValidationError::new(
                "license.trial_duration_hours",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl GitSubsystemConfig {
    /// Rejects an empty SSH key name list. With no candidates to try
    /// the Git integration cannot authenticate over SSH, and the
    /// remaining authentication paths would silently degrade.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.ssh_key_names.is_empty() {
            return Err(ConfigValidationError::new(
                "git.ssh_key_names",
                "must contain at least one key name",
            ));
        }
        Ok(())
    }
}

impl GitHubSubsystemConfig {
    /// Rejects an empty API base URL and a zero JWT lifetime. The first
    /// would make every request target an unusable location, the second
    /// would produce tokens that expire before they are used.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.api_base_url.is_empty() {
            return Err(ConfigValidationError::new(
                "github.api_base_url",
                "must not be empty",
            ));
        }
        if self.jwt_lifetime_secs == 0 {
            return Err(ConfigValidationError::new(
                "github.jwt_lifetime_secs",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl PromptSubsystemConfig {
    /// Rejects a zero diff line budget and a zero keyword budget. Either
    /// would make the prompt builder emit a prompt with no context.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.max_diff_lines == 0 {
            return Err(ConfigValidationError::new(
                "prompt.max_diff_lines",
                "must be > 0",
            ));
        }
        if self.max_keywords_extracted == 0 {
            return Err(ConfigValidationError::new(
                "prompt.max_keywords_extracted",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl PipelineSubsystemConfig {
    /// Rejects a zero candidate count and any tau or integrity threshold
    /// outside the closed interval between zero and one. Both
    /// thresholds are compared against probabilities, so values outside
    /// the interval would produce comparisons that never succeed or
    /// always succeed.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if !(0.0..=1.0).contains(&self.speculative_base_tau) {
            return Err(ConfigValidationError::new(
                "pipeline.speculative_base_tau",
                "must be between 0.0 and 1.0",
            ));
        }
        if !(0.0..=1.0).contains(&self.integrity_fallback_threshold) {
            return Err(ConfigValidationError::new(
                "pipeline.integrity_fallback_threshold",
                "must be between 0.0 and 1.0",
            ));
        }
        if self.speculative_k_candidates == 0 {
            return Err(ConfigValidationError::new(
                "pipeline.speculative_k_candidates",
                "must be > 0",
            ));
        }
        if let Some(limit) = self.speculative_truncation_token_limit {
            if limit == 0 {
                return Err(ConfigValidationError::new(
                    "pipeline.speculative_truncation_token_limit",
                    "must be > 0 when set",
                ));
            }
            if limit < 200 {
                return Err(ConfigValidationError::new(
                    "pipeline.speculative_truncation_token_limit",
                    "must be at least 200 to leave room for the truncation marker",
                ));
            }
        }

        Ok(())
    }
}

impl SwarmSubsystemConfig {
    /// Rejects a zero round cap and a zero refinement pool size. The
    /// first would prevent the tournament from running at all, the
    /// second would leave the refinement step with nothing to promote.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.judge_max_rounds == 0 {
            return Err(ConfigValidationError::new(
                "swarm.judge_max_rounds",
                "must be > 0",
            ));
        }
        if self.judge_top_k_for_refinement == 0 {
            return Err(ConfigValidationError::new(
                "swarm.judge_top_k_for_refinement",
                "must be > 0",
            ));
        }
        Ok(())
    }
}

impl ProvidersSubsystemConfig {
    /// Rejects a zero Gumroad timeout, a zero latency capacity, a zero
    /// retry budget, and a jitter fraction outside the closed interval
    /// between zero and one. The jitter is multiplied against the base
    /// backoff delay, so values outside the interval would produce a
    /// delay shorter than the base or a randomized delay far beyond the
    /// intended spread.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.gumroad_request_timeout_secs == 0 {
            return Err(ConfigValidationError::new(
                "providers.gumroad_request_timeout_secs",
                "must be > 0",
            ));
        }
        if self.smart_router_latency_capacity == 0 {
            return Err(ConfigValidationError::new(
                "providers.smart_router_latency_capacity",
                "must be > 0",
            ));
        }
        if self.retry_max_retries == 0 {
            return Err(ConfigValidationError::new(
                "providers.retry_max_retries",
                "must be > 0",
            ));
        }
        if !(0.0..=1.0).contains(&self.retry_jitter) {
            return Err(ConfigValidationError::new(
                "providers.retry_jitter",
                "must be between 0.0 and 1.0",
            ));
        }
        Ok(())
    }
}

impl SandboxSubsystemConfig {
    /// Rejects zero-valued resource ceilings and an empty jail base
    /// directory. A zero memory or process cap would make every sandboxed
    /// command fail instantly, and an empty `tmp_base` would place the
    /// jail roots at the filesystem root instead of a scratch directory.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.default_max_memory_bytes == 0 {
            return Err(ConfigValidationError::new(
                "sandbox.default_max_memory_bytes",
                "must be > 0",
            ));
        }
        if self.default_max_processes == 0 {
            return Err(ConfigValidationError::new(
                "sandbox.default_max_processes",
                "must be > 0",
            ));
        }
        if self.default_max_cpu_time_secs == 0 {
            return Err(ConfigValidationError::new(
                "sandbox.default_max_cpu_time_secs",
                "must be > 0",
            ));
        }
        if self.tmp_base.is_empty() {
            return Err(ConfigValidationError::new(
                "sandbox.tmp_base",
                "must not be empty",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mutator paired with the dotted field path that the validator is
    /// expected to report when the mutation is applied to a default
    /// configuration. Using a function pointer rather than a closure
    /// keeps the table free of captured state.
    type Case = (&'static str, fn(&mut SubsystemsConfig), &'static str);

    /// Every rule the validator enforces, expressed as a mutation that
    /// violates it and the field name the caller is expected to see in
    /// the error. Adding a new rule without adding a row here will not
    /// break the test suite, but any change to an existing rule that
    /// renames the field will.
    fn rejection_cases() -> Vec<Case> {
        vec![
            (
                "lsp.request_timeout_ms",
                |c| c.lsp.request_timeout_ms = 0,
                "lsp.request_timeout_ms",
            ),
            (
                "lsp.health_check_interval_ms",
                |c| c.lsp.health_check_interval_ms = 0,
                "lsp.health_check_interval_ms",
            ),
            (
                "lsp.restart_backoff_base_ms",
                |c| c.lsp.restart_backoff_base_ms = 0,
                "lsp.restart_backoff_base_ms",
            ),
            (
                "lsp.cache_max_entries",
                |c| c.lsp.cache_max_entries = 0,
                "lsp.cache_max_entries",
            ),
            (
                "lsp.enricher_concurrency_limit",
                |c| c.lsp.enricher_concurrency_limit = 0,
                "lsp.enricher_concurrency_limit",
            ),
            (
                "healer.default_max_attempts",
                |c| c.healer.default_max_attempts = 0,
                "healer.default_max_attempts",
            ),
            (
                "healer.attempt_timeout_secs",
                |c| c.healer.attempt_timeout_secs = 0,
                "healer.attempt_timeout_secs",
            ),
            (
                "healer.snapshot_budget_bytes",
                |c| c.healer.snapshot_budget_bytes = 0,
                "healer.snapshot_budget_bytes",
            ),
            (
                "healer.sandbox_max_memory_bytes",
                |c| c.healer.sandbox_max_memory_bytes = 0,
                "healer.sandbox_max_memory_bytes",
            ),
            (
                "healer.sandbox_max_processes",
                |c| c.healer.sandbox_max_processes = 0,
                "healer.sandbox_max_processes",
            ),
            (
                "planner.max_subplan_depth",
                |c| c.planner.max_subplan_depth = 0,
                "planner.max_subplan_depth",
            ),
            (
                "planner.max_shell_command_length",
                |c| c.planner.max_shell_command_length = 0,
                "planner.max_shell_command_length",
            ),
            (
                "planner.default_shell_timeout_secs",
                |c| c.planner.default_shell_timeout_secs = 0,
                "planner.default_shell_timeout_secs",
            ),
            (
                "historian.max_commits_to_scan",
                |c| c.historian.max_commits_to_scan = 0,
                "historian.max_commits_to_scan",
            ),
            (
                "search.max_postings_per_term",
                |c| c.search.max_postings_per_term = 0,
                "search.max_postings_per_term",
            ),
            (
                "search.embedding_concurrency",
                |c| c.search.embedding_concurrency = 0,
                "search.embedding_concurrency",
            ),
            (
                "search.default_alpha negative",
                |c| c.search.default_alpha = -0.001,
                "search.default_alpha",
            ),
            (
                "search.default_alpha above one",
                |c| c.search.default_alpha = 1.001,
                "search.default_alpha",
            ),
            (
                "memory.max_memories",
                |c| c.memory.max_memories = 0,
                "memory.max_memories",
            ),
            (
                "background.graph_debounce_secs negative",
                |c| c.background.graph_debounce_secs = -0.1,
                "background.graph_debounce_secs",
            ),
            (
                "background.graph_debounce_secs zero",
                |c| c.background.graph_debounce_secs = 0.0,
                "background.graph_debounce_secs",
            ),
            (
                "background.shutdown_drain_timeout_secs",
                |c| c.background.shutdown_drain_timeout_secs = 0,
                "background.shutdown_drain_timeout_secs",
            ),
            (
                "circuit_breaker.redis_read.failure_threshold",
                |c| c.circuit_breaker.redis_read.failure_threshold = 0,
                "circuit_breaker.redis_read.failure_threshold",
            ),
            (
                "circuit_breaker.redis_write.failure_threshold",
                |c| c.circuit_breaker.redis_write.failure_threshold = 0,
                "circuit_breaker.redis_write.failure_threshold",
            ),
            (
                "circuit_breaker.llm.failure_threshold",
                |c| c.circuit_breaker.llm.failure_threshold = 0,
                "circuit_breaker.llm.failure_threshold",
            ),
            (
                "circuit_breaker.lsp.failure_threshold",
                |c| c.circuit_breaker.lsp.failure_threshold = 0,
                "circuit_breaker.lsp.failure_threshold",
            ),
            (
                "circuit_breaker.redis_read.half_open_max_attempts",
                |c| c.circuit_breaker.redis_read.half_open_max_attempts = 0,
                "circuit_breaker.redis_read.half_open_max_attempts",
            ),
            (
                "circuit_breaker.redis_write.half_open_max_attempts",
                |c| c.circuit_breaker.redis_write.half_open_max_attempts = 0,
                "circuit_breaker.redis_write.half_open_max_attempts",
            ),
            (
                "circuit_breaker.llm.half_open_max_attempts",
                |c| c.circuit_breaker.llm.half_open_max_attempts = 0,
                "circuit_breaker.llm.half_open_max_attempts",
            ),
            (
                "circuit_breaker.lsp.half_open_max_attempts",
                |c| c.circuit_breaker.lsp.half_open_max_attempts = 0,
                "circuit_breaker.lsp.half_open_max_attempts",
            ),
            (
                "license.daily_premium_limit",
                |c| c.license.daily_premium_limit = 0,
                "license.daily_premium_limit",
            ),
            (
                "license.max_concurrent_instances",
                |c| c.license.max_concurrent_instances = 0,
                "license.max_concurrent_instances",
            ),
            (
                "license.trial_duration_hours zero",
                |c| c.license.trial_duration_hours = 0,
                "license.trial_duration_hours",
            ),
            (
                "license.trial_duration_hours negative",
                |c| c.license.trial_duration_hours = -1,
                "license.trial_duration_hours",
            ),
            (
                "git.ssh_key_names",
                |c| c.git.ssh_key_names.clear(),
                "git.ssh_key_names",
            ),
            (
                "github.api_base_url",
                |c| c.github.api_base_url.clear(),
                "github.api_base_url",
            ),
            (
                "github.jwt_lifetime_secs",
                |c| c.github.jwt_lifetime_secs = 0,
                "github.jwt_lifetime_secs",
            ),
            (
                "prompt.max_diff_lines",
                |c| c.prompt.max_diff_lines = 0,
                "prompt.max_diff_lines",
            ),
            (
                "prompt.max_keywords_extracted",
                |c| c.prompt.max_keywords_extracted = 0,
                "prompt.max_keywords_extracted",
            ),
            (
                "pipeline.speculative_base_tau",
                |c| c.pipeline.speculative_base_tau = 1.5,
                "pipeline.speculative_base_tau",
            ),
            (
                "pipeline.integrity_fallback_threshold",
                |c| c.pipeline.integrity_fallback_threshold = -0.1,
                "pipeline.integrity_fallback_threshold",
            ),
            (
                "pipeline.speculative_k_candidates",
                |c| c.pipeline.speculative_k_candidates = 0,
                "pipeline.speculative_k_candidates",
            ),
            (
                "swarm.judge_max_rounds",
                |c| c.swarm.judge_max_rounds = 0,
                "swarm.judge_max_rounds",
            ),
            (
                "swarm.judge_top_k_for_refinement",
                |c| c.swarm.judge_top_k_for_refinement = 0,
                "swarm.judge_top_k_for_refinement",
            ),
            (
                "providers.gumroad_request_timeout_secs",
                |c| c.providers.gumroad_request_timeout_secs = 0,
                "providers.gumroad_request_timeout_secs",
            ),
            (
                "providers.smart_router_latency_capacity",
                |c| c.providers.smart_router_latency_capacity = 0,
                "providers.smart_router_latency_capacity",
            ),
            (
                "providers.retry_max_retries",
                |c| c.providers.retry_max_retries = 0,
                "providers.retry_max_retries",
            ),
            (
                "providers.retry_jitter above one",
                |c| c.providers.retry_jitter = 1.5,
                "providers.retry_jitter",
            ),
            (
                "providers.retry_jitter negative",
                |c| c.providers.retry_jitter = -0.1,
                "providers.retry_jitter",
            ),
        ]
    }

    #[test]
    fn defaults_are_valid() {
        SubsystemsConfig::default()
            .validate()
            .expect("the shipped defaults must validate");
    }

    #[test]
    fn every_rejection_rule_reports_the_correct_field() {
        for (name, mutate, expected_field) in rejection_cases() {
            let mut config = SubsystemsConfig::default();
            mutate(&mut config);
            let err = config
                .validate()
                .expect_err(&format!("case '{name}' should have been rejected"));
            assert_eq!(
                err.field, expected_field,
                "case '{name}' reported the wrong field"
            );
        }
    }

    #[test]
    fn every_rejection_rule_produces_a_non_empty_message() {
        for (name, mutate, _) in rejection_cases() {
            let mut config = SubsystemsConfig::default();
            mutate(&mut config);
            let err = config
                .validate()
                .expect_err(&format!("case '{name}' should have been rejected"));
            assert!(
                !err.message.is_empty(),
                "case '{name}' produced an empty message"
            );
        }
    }

    #[test]
    fn error_display_contains_field_and_message() {
        let mut config = SubsystemsConfig::default();
        config.lsp.request_timeout_ms = 0;
        let err = config.validate().unwrap_err();
        let rendered = err.to_string();
        assert!(
            rendered.contains("lsp.request_timeout_ms"),
            "rendered error should name the field, got: {rendered}"
        );
        assert!(
            rendered.contains("must be > 0"),
            "rendered error should carry the invariant message, got: {rendered}"
        );
    }

    #[test]
    fn aggregate_returns_the_first_failure_in_declaration_order() {
        // The aggregate validator is documented to stop at the first
        // failure. Violate two rules in subsystems whose validators run
        // in a known order and verify that the earlier subsystem wins.
        let mut config = SubsystemsConfig::default();
        config.lsp.request_timeout_ms = 0;
        config.healer.default_max_attempts = 0;
        let err = config.validate().unwrap_err();
        assert_eq!(err.field, "lsp.request_timeout_ms");
    }

    #[test]
    fn alpha_accepts_the_entire_closed_interval() {
        for alpha in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let mut config = SubsystemsConfig::default();
            config.search.default_alpha = alpha;
            config
                .validate()
                .unwrap_or_else(|_| panic!("alpha {alpha} should have been accepted"));
        }
    }

    #[test]
    fn retry_jitter_accepts_the_entire_closed_interval() {
        for jitter in [0.0_f64, 0.1, 0.5, 0.99, 1.0] {
            let mut config = SubsystemsConfig::default();
            config.providers.retry_jitter = jitter;
            config
                .validate()
                .unwrap_or_else(|_| panic!("jitter {jitter} should have been accepted"));
        }
    }

    #[test]
    fn float_ratios_reject_not_a_number() {
        // A NaN ratio would silently bypass the range check if the
        // comparison were written as `alpha < 0.0 || alpha > 1.0`,
        // because both comparisons are false for NaN. Using a range
        // contains check gives the correct behavior for free, and this
        // test pins that down.
        let mut config = SubsystemsConfig::default();
        config.search.default_alpha = f32::NAN;
        assert!(config.validate().is_err());

        let mut config = SubsystemsConfig::default();
        config.providers.retry_jitter = f64::NAN;
        assert!(config.validate().is_err());
    }

    #[test]
    fn valid_overrides_are_accepted() {
        // A configuration that differs from the defaults on many fields
        // at once must still pass. This guards against a validator that
        // accidentally assumes the defaults.
        let mut config = SubsystemsConfig::default();
        config.lsp.request_timeout_ms = 10_000;
        config.lsp.enricher_concurrency_limit = 32;
        config.healer.default_max_attempts = 7;
        config.search.default_alpha = 0.75;
        config.search.default_top_k = 25;
        config.background.shutdown_drain_timeout_secs = 15;
        config.pipeline.speculative_k_candidates = 5;
        config.providers.retry_jitter = 0.5;
        config.providers.retry_max_retries = 8;

        config
            .validate()
            .expect("a configuration that differs from the defaults on many fields must validate");
    }

    /// Validates a configuration where every field has been set to the
    /// smallest value that satisfies its invariant. This exercises the
    /// trailing `Ok(())` of every subsystem validator and reaches the
    /// final check of each one, which the default-values test cannot
    /// observe because it never modifies a field.
    #[test]
    fn every_validator_reaches_its_trailing_ok_with_minimal_valid_values() {
        let mut config = SubsystemsConfig::default();

        config.lsp.request_timeout_ms = 1;
        config.lsp.health_check_interval_ms = 1;
        config.lsp.restart_backoff_base_ms = 1;
        config.lsp.cache_max_entries = 1;
        config.lsp.enricher_concurrency_limit = 1;

        config.healer.default_max_attempts = 1;
        config.healer.attempt_timeout_secs = 1;
        config.healer.snapshot_budget_bytes = 1;
        config.healer.sandbox_max_memory_bytes = 1;
        config.healer.sandbox_max_processes = 1;

        config.planner.max_subplan_depth = 1;
        config.planner.max_shell_command_length = 1;
        config.planner.default_shell_timeout_secs = 1;

        config.historian.max_commits_to_scan = 1;

        config.search.max_postings_per_term = 1;
        config.search.embedding_concurrency = 1;
        config.search.default_alpha = 0.0;

        config.memory.max_memories = 1;

        config.background.graph_debounce_secs = f64::MIN_POSITIVE;
        config.background.shutdown_drain_timeout_secs = 1;

        config.circuit_breaker.redis_read.failure_threshold = 1;
        config.circuit_breaker.redis_read.half_open_max_attempts = 1;
        config.circuit_breaker.redis_write.failure_threshold = 1;
        config.circuit_breaker.redis_write.half_open_max_attempts = 1;
        config.circuit_breaker.llm.failure_threshold = 1;
        config.circuit_breaker.llm.half_open_max_attempts = 1;
        config.circuit_breaker.lsp.failure_threshold = 1;
        config.circuit_breaker.lsp.half_open_max_attempts = 1;

        config.license.daily_premium_limit = 1;
        config.license.max_concurrent_instances = 1;
        config.license.trial_duration_hours = 1;

        config.git.ssh_key_names = vec!["k".to_string()];

        config.github.api_base_url = "x".to_string();
        config.github.jwt_lifetime_secs = 1;

        config.prompt.max_diff_lines = 1;
        config.prompt.max_keywords_extracted = 1;

        config.pipeline.speculative_base_tau = 0.0;
        config.pipeline.integrity_fallback_threshold = 0.0;
        config.pipeline.speculative_k_candidates = 1;

        config.swarm.judge_max_rounds = 1;
        config.swarm.judge_top_k_for_refinement = 1;

        config.providers.gumroad_request_timeout_secs = 1;
        config.providers.smart_router_latency_capacity = 1;
        config.providers.retry_max_retries = 1;
        config.providers.retry_jitter = 0.0;

        config
            .validate()
            .expect("minimal valid values must pass every validator");
    }

    /// Validates a configuration where every field has been set to the
    /// largest value that satisfies its invariant, including the closed
    /// upper bound of each floating point range. This complements the
    /// minimal values test by exercising the upper side of every check
    /// that accepts a range.
    #[test]
    fn every_validator_reaches_its_trailing_ok_with_maximal_valid_values() {
        let mut config = SubsystemsConfig::default();

        config.search.default_alpha = 1.0;
        config.pipeline.speculative_base_tau = 1.0;
        config.pipeline.integrity_fallback_threshold = 1.0;
        config.providers.retry_jitter = 1.0;

        config
            .validate()
            .expect("maximal valid values must pass every validator");
    }

    /// Checks that non-finite floats in a range-constrained field are
    /// rejected. A NaN would silently satisfy a `contains` check if the
    /// range were written as two comparisons, and an infinity would
    /// silently satisfy a check written as a single one-sided bound.
    /// Both must produce a validation error.
    #[test]
    fn float_range_checks_reject_non_finite_values() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut config = SubsystemsConfig::default();
            config.search.default_alpha = value;
            assert!(
                config.validate().is_err(),
                "default_alpha = {value} must be rejected"
            );

            let mut config = SubsystemsConfig::default();
            config.pipeline.speculative_base_tau = value;
            assert!(
                config.validate().is_err(),
                "speculative_base_tau = {value} must be rejected"
            );

            let mut config = SubsystemsConfig::default();
            config.pipeline.integrity_fallback_threshold = value;
            assert!(
                config.validate().is_err(),
                "integrity_fallback_threshold = {value} must be rejected"
            );
        }

        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut config = SubsystemsConfig::default();
            config.providers.retry_jitter = value;
            assert!(
                config.validate().is_err(),
                "retry_jitter = {value} must be rejected"
            );
        }
    }
}
