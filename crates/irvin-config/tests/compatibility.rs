//! Contract regression tests for the `irvin-config` crate.
//!
//! The values pinned here are deliberately frozen. The engine ships with
//! a set of default subsystem configurations and those defaults are part
//! of the public contract because operators rely on them without stating
//! them explicitly. A change to a default is a behavior change for every
//! deployment, and a rename of a JSON field is a breaking change for
//! every existing `.irvin.json` file. This file is the mechanism that
//! catches such a change before it reaches a release.
//!
//! Three levels of test cover the contract. A golden snapshot compares
//! the complete serialized default configuration against a literal
//! embedded in the source, so it catches any value change, any rename,
//! any addition, and any type change in a single assertion. Per
//! subsystem tests check each field individually and produce a precise
//! failure message that names the field when the snapshot test fails and
//! the cause is not obvious from the diff. Wire format tests exercise
//! the partial merge behavior that the `.irvin.json` loader depends on
//! and the forward compatibility that lets newer configuration files be
//! read by older binaries.

use irvin_config::*;

/// The complete serialized representation of `SubsystemsConfig::default()`.
///
/// When this test fails, the diff between the pinned literal and the
/// actual output names the field whose default or JSON key changed. A
/// deliberate change requires updating both the struct definition in the
/// crate and this literal in the same commit, which is the point: the
/// reviewer sees the wire format change as part of the diff.
///
/// Field ordering inside each JSON object follows the declaration order
/// of the struct fields. Reordering fields in the struct also reorders
/// the JSON output, so a reorder will fail this test. That is
/// intentional, because a field reorder changes the byte-for-byte output
/// of `serde_json::to_string` and any snapshot-based downstream consumer
/// that hashes the serialized form will observe a spurious change.
const PINNED_DEFAULT_JSON: &str = r#"{
  "lsp": {
    "request_timeout_ms": 5000,
    "health_check_interval_ms": 30000,
    "max_restarts": 3,
    "restart_backoff_base_ms": 2000,
    "spawn_timeout_ms": 10000,
    "init_timeout_ms": 15000,
    "cache_max_entries": 5000,
    "cache_time_to_idle_secs": 300,
    "hybrid_query_timeout_ms": 3000,
    "context_lsp_timeout_ms": 3000,
    "enricher_lsp_timeout_ms": 500,
    "enricher_concurrency_limit": 10
  },
  "healer": {
    "default_max_attempts": 3,
    "attempt_timeout_secs": 300,
    "verify_command": "cargo test",
    "snapshot_budget_bytes": 52428800,
    "max_diff_storage_size": 8192,
    "max_fallback_files": 5,
    "max_keywords": 10,
    "sandbox_max_memory_bytes": 2147483648,
    "sandbox_max_processes": 64,
    "sandbox_allow_network": false
  },
  "planner": {
    "max_subplan_depth": 3,
    "max_shell_command_length": 4096,
    "default_shell_timeout_secs": 60,
    "default_verify_timeout_secs": 120,
    "max_task_retries": 3,
    "shell_sandbox_max_memory_bytes": 536870912,
    "shell_sandbox_max_processes": 32
  },
  "historian": {
    "max_commits_to_scan": 5000,
    "max_symbols_per_commit": 10,
    "search_top_k": 20
  },
  "search": {
    "max_postings_per_term": 5000,
    "embedding_concurrency": 32,
    "default_top_k": 10,
    "default_alpha": 0.5,
    "default_depth": 2,
    "hnsw_connectivity": 16,
    "hnsw_expansion_add": 200,
    "hnsw_expansion_search": 200
  },
  "memory": {
    "max_memories": 10000,
    "default_top_k": 10,
    "default_recall_confidence": 0.5,
    "default_recall_importance": 0.3,
    "default_recall_max_age_days": 90,
    "default_recall_max_memories": 10
  },
  "background": {
    "graph_debounce_secs": 1.5,
    "memory_optimize_interval_secs": 600,
    "search_update_interval_secs": 300,
    "rule_reload_interval_secs": 300,
    "historian_index_interval_secs": 600,
    "historian_max_commits_per_tick": 5000,
    "subscription_verify_interval_secs": 43200,
    "subscription_verify_initial_delay_secs": 30,
    "policy_integrate_interval_secs": 3600,
    "shutdown_drain_timeout_secs": 5
  },
  "circuit_breaker": {
    "redis_read": {
      "failure_threshold": 5,
      "timeout_window_secs": 30,
      "retry_timeout_secs": 60,
      "half_open_max_attempts": 1
    },
    "redis_write": {
      "failure_threshold": 3,
      "timeout_window_secs": 30,
      "retry_timeout_secs": 120,
      "half_open_max_attempts": 1
    },
    "llm": {
      "failure_threshold": 3,
      "timeout_window_secs": 60,
      "retry_timeout_secs": 120,
      "half_open_max_attempts": 1
    },
    "lsp": {
      "failure_threshold": 5,
      "timeout_window_secs": 30,
      "retry_timeout_secs": 60,
      "half_open_max_attempts": 1
    }
  },
  "git": {
    "default_remote": "origin",
    "ssh_key_names": [
      "id_ed25519",
      "id_rsa",
      "id_ecdsa",
      "id_dsa"
    ],
    "git_username_env": "GIT_USERNAME",
    "git_password_env": "GIT_PASSWORD",
    "auto_init": false,
    "default_signature_name": "Irvin User",
    "default_signature_email": "user@irvin.ai"
  },
  "github": {
    "api_base_url": "https://api.github.com",
    "service_name": "irvin",
    "app_id_key": "github_app_id",
    "installation_id_key": "github_installation_id",
    "private_key_key": "github_private_key",
    "owner_key": "github_owner",
    "repo_key": "github_repo",
    "jwt_lifetime_secs": 600
  },
  "prompt": {
    "max_diff_lines": 200,
    "max_related_snippets": 5,
    "max_memories": 5,
    "max_structural_blocks": 8,
    "max_keywords_extracted": 10,
    "max_code_preview_chars": 4000
  },
  "pipeline": {
    "speculative_k_candidates": 3,
    "speculative_base_temperature": 0.5,
    "speculative_temperature_step": 0.5,
    "speculative_base_tau": 0.45,
    "speculative_ratio_penalty": 0.15,
    "calibrator_base_tau": 0.45,
    "calibrator_target_error_rate": 0.05,
    "calibrator_window_size": 50,
    "calibrator_gain": 2.0,
    "calibrator_tool_success_weight": 0.3,
    "integrity_fallback_threshold": 0.8,
    "recent_blocks_always_keep": 3,
    "speculative_truncation_token_limit": null
  },
  "swarm": {
    "default_max_agents": 0,
    "default_timeout_secs": 600,
    "default_max_fix_attempts": 3,
    "default_subgraph_depth": 3,
    "judge_max_rounds": 3,
    "judge_nash_tolerance": 0.01,
    "judge_top_k_for_refinement": 2,
    "judge_max_consecutive_regressions": 2,
    "judge_regression_threshold": 0.01,
    "judge_max_prompt_tokens": 1024
  },
  "providers": {
    "gumroad_request_timeout_secs": 30,
    "smart_router_cost_ceiling_usd": 0.05,
    "smart_router_latency_capacity": 64,
    "smart_router_default_latency_ms": 2000,
    "smart_router_p95_latency_ms": 5000,
    "retry_max_retries": 3,
    "retry_base_delay_ms": 500,
    "retry_max_delay_ms": 30000,
    "retry_jitter": 0.15,
    "multi_provider_daily_budget_usd": 0.0
  },
  "sandbox": {
    "disabled": false,
    "allow_unsafe_fallback": false,
    "tmp_base": "/tmp",
    "default_max_memory_bytes": 2147483648,
    "default_max_processes": 64,
    "default_max_cpu_time_secs": 300
  }
}"#;

#[test]
fn default_configuration_matches_the_pinned_snapshot() {
    let actual = serde_json::to_string_pretty(&SubsystemsConfig::default())
        .expect("serialization of the default configuration must not fail");
    assert_eq!(
        actual, PINNED_DEFAULT_JSON,
        "the serialized default configuration no longer matches the pinned snapshot. \
         If the change is intentional, update PINNED_DEFAULT_JSON in this file."
    );
}

#[test]
fn empty_json_deserializes_to_a_configuration_that_serializes_to_the_snapshot() {
    // The struct level serde(default) attribute promises that `{}` yields
    // the same configuration as `SubsystemsConfig::default()`. This test
    // pins that promise by comparing the serialized form of both values
    // rather than comparing a handful of fields, which would miss any
    // field that has a per-field default that disagrees with the
    // struct-level Default impl.
    let from_empty: SubsystemsConfig =
        serde_json::from_str("{}").expect("empty JSON must deserialize");
    let actual = serde_json::to_string_pretty(&from_empty)
        .expect("serialization of the empty-derived configuration must not fail");
    assert_eq!(actual, PINNED_DEFAULT_JSON);
}

#[test]
fn top_level_keys_are_the_documented_set() {
    // The snapshot already covers this implicitly, but a dedicated test
    // produces a clearer failure message when a subsystem is added or
    // removed. It also catches the case where a field is added and its
    // default value happens to serialize to something that matches the
    // snapshot of a different field, which would be extremely unlikely
    // but not impossible.
    let value = serde_json::to_value(SubsystemsConfig::default())
        .expect("serialization must not fail");
    let object = value
        .as_object()
        .expect("the default configuration serializes to a JSON object");
    let mut actual: Vec<&str> = object.keys().map(String::as_str).collect();
    actual.sort_unstable();

    let mut expected = vec![
        "background",
        "circuit_breaker",
        "git",
        "github",
        "healer",
        "historian",
        "lsp",
        "memory",
        "pipeline",
        "planner",
        "prompt",
        "providers",
        "sandbox",
        "search",
        "swarm",
    ];
    expected.sort_unstable();

    assert_eq!(
        actual, expected,
        "the top-level set of subsystem names has changed. Update this list and \
         PINNED_DEFAULT_JSON together with the struct definition."
    );
}

// These tests duplicate coverage that the golden snapshot already
// provides, on purpose. When a default changes, the snapshot test fails
// with a large diff and the per-subsystem test fails with a message that
// names the exact field. Keeping both gives reviewers a fast path to the
// cause of a failure.

#[test]
fn lsp_defaults_match_documented_values() {
    let c = LspSubsystemConfig::default();
    assert_eq!(c.request_timeout_ms, 5_000);
    assert_eq!(c.health_check_interval_ms, 30_000);
    assert_eq!(c.max_restarts, 3);
    assert_eq!(c.restart_backoff_base_ms, 2_000);
    assert_eq!(c.spawn_timeout_ms, 10_000);
    assert_eq!(c.init_timeout_ms, 15_000);
    assert_eq!(c.cache_max_entries, 5_000);
    assert_eq!(c.cache_time_to_idle_secs, 300);
    assert_eq!(c.hybrid_query_timeout_ms, 3_000);
    assert_eq!(c.context_lsp_timeout_ms, 3_000);
    assert_eq!(c.enricher_lsp_timeout_ms, 500);
    assert_eq!(c.enricher_concurrency_limit, 10);
}

#[test]
fn healer_defaults_match_documented_values() {
    let c = HealerSubsystemConfig::default();
    assert_eq!(c.default_max_attempts, 3);
    assert_eq!(c.attempt_timeout_secs, 300);
    assert_eq!(c.verify_command, "cargo test");
    assert_eq!(c.snapshot_budget_bytes, 50 * 1024 * 1024);
    assert_eq!(c.max_diff_storage_size, 8_192);
    assert_eq!(c.max_fallback_files, 5);
    assert_eq!(c.max_keywords, 10);
    assert_eq!(c.sandbox_max_memory_bytes, 2 * 1024 * 1024 * 1024);
    assert_eq!(c.sandbox_max_processes, 64);
    assert!(!c.sandbox_allow_network);
}

#[test]
fn planner_defaults_match_documented_values() {
    let c = PlannerSubsystemConfig::default();
    assert_eq!(c.max_subplan_depth, 3);
    assert_eq!(c.max_shell_command_length, 4_096);
    assert_eq!(c.default_shell_timeout_secs, 60);
    assert_eq!(c.default_verify_timeout_secs, 120);
    assert_eq!(c.max_task_retries, 3);
    assert_eq!(c.shell_sandbox_max_memory_bytes, 512 * 1024 * 1024);
    assert_eq!(c.shell_sandbox_max_processes, 32);
}

#[test]
fn historian_defaults_match_documented_values() {
    let c = HistorianSubsystemConfig::default();
    assert_eq!(c.max_commits_to_scan, 5_000);
    assert_eq!(c.max_symbols_per_commit, 10);
    assert_eq!(c.search_top_k, 20);
}

#[test]
fn search_defaults_match_documented_values() {
    let c = SearchSubsystemConfig::default();
    assert_eq!(c.max_postings_per_term, 5_000);
    assert_eq!(c.embedding_concurrency, 32);
    assert_eq!(c.default_top_k, 10);
    assert_eq!(c.default_alpha, 0.5);
    assert_eq!(c.default_depth, 2);
    assert_eq!(c.hnsw_connectivity, 16);
    assert_eq!(c.hnsw_expansion_add, 200);
    assert_eq!(c.hnsw_expansion_search, 200);
}

#[test]
fn memory_defaults_match_documented_values() {
    let c = MemorySubsystemConfig::default();
    assert_eq!(c.max_memories, 10_000);
    assert_eq!(c.default_top_k, 10);
    assert_eq!(c.default_recall_confidence, 0.5);
    assert_eq!(c.default_recall_importance, 0.3);
    assert_eq!(c.default_recall_max_age_days, 90);
    assert_eq!(c.default_recall_max_memories, 10);
}

#[test]
fn background_defaults_match_documented_values() {
    let c = BackgroundSubsystemConfig::default();
    assert_eq!(c.graph_debounce_secs, 1.5);
    assert_eq!(c.memory_optimize_interval_secs, 600);
    assert_eq!(c.search_update_interval_secs, 300);
    assert_eq!(c.rule_reload_interval_secs, 300);
    assert_eq!(c.historian_index_interval_secs, 600);
    assert_eq!(c.historian_max_commits_per_tick, 5_000);
    assert_eq!(c.subscription_verify_interval_secs, 12 * 60 * 60);
    assert_eq!(c.subscription_verify_initial_delay_secs, 30);
    assert_eq!(c.policy_integrate_interval_secs, 3_600);
    assert_eq!(c.shutdown_drain_timeout_secs, 5);
}

#[test]
fn circuit_breaker_defaults_match_documented_values() {
    let c = CircuitBreakerSubsystemConfig::default();
    assert_eq!(c.redis_read.failure_threshold, 5);
    assert_eq!(c.redis_read.timeout_window_secs, 30);
    assert_eq!(c.redis_read.retry_timeout_secs, 60);
    assert_eq!(c.redis_read.half_open_max_attempts, 1);
    assert_eq!(c.redis_write.failure_threshold, 3);
    assert_eq!(c.redis_write.timeout_window_secs, 30);
    assert_eq!(c.redis_write.retry_timeout_secs, 120);
    assert_eq!(c.redis_write.half_open_max_attempts, 1);
    assert_eq!(c.llm.failure_threshold, 3);
    assert_eq!(c.llm.timeout_window_secs, 60);
    assert_eq!(c.llm.retry_timeout_secs, 120);
    assert_eq!(c.llm.half_open_max_attempts, 1);
    assert_eq!(c.lsp.failure_threshold, 5);
    assert_eq!(c.lsp.timeout_window_secs, 30);
    assert_eq!(c.lsp.retry_timeout_secs, 60);
    assert_eq!(c.lsp.half_open_max_attempts, 1);
}

#[test]
fn license_defaults_match_documented_values() {
    let c = LicenseSubsystemConfig::default();
    assert_eq!(c.daily_premium_limit, 200);
    assert_eq!(c.max_concurrent_instances, 5);
    assert_eq!(c.trial_duration_hours, 336);
    assert_eq!(c.trial_interaction_limit, 100_000);
    assert_eq!(c.degraded_max_iterations, 25);
    assert_eq!(c.docker_degraded_limit, 10);
    assert_eq!(c.docker_trial_limit, 1_000);
    assert_eq!(c.max_grace_attempts, 3);
    assert_eq!(c.rate_limit_lock_timeout_ms, 2_000);
}

#[test]
fn git_defaults_match_documented_values() {
    let c = GitSubsystemConfig::default();
    assert_eq!(c.default_remote, "origin");
    assert_eq!(c.ssh_key_names, ["id_ed25519", "id_rsa", "id_ecdsa", "id_dsa"]);
    assert_eq!(c.git_username_env, "GIT_USERNAME");
    assert_eq!(c.git_password_env, "GIT_PASSWORD");
    assert!(!c.auto_init);
    assert_eq!(c.default_signature_name, "Irvin User");
    assert_eq!(c.default_signature_email, "user@irvin.ai");
}

#[test]
fn github_defaults_match_documented_values() {
    let c = GitHubSubsystemConfig::default();
    assert_eq!(c.api_base_url, "https://api.github.com");
    assert_eq!(c.service_name, "irvin");
    assert_eq!(c.app_id_key, "github_app_id");
    assert_eq!(c.installation_id_key, "github_installation_id");
    assert_eq!(c.private_key_key, "github_private_key");
    assert_eq!(c.owner_key, "github_owner");
    assert_eq!(c.repo_key, "github_repo");
    assert_eq!(c.jwt_lifetime_secs, 600);
}

#[test]
fn prompt_defaults_match_documented_values() {
    let c = PromptSubsystemConfig::default();
    assert_eq!(c.max_diff_lines, 200);
    assert_eq!(c.max_related_snippets, 5);
    assert_eq!(c.max_memories, 5);
    assert_eq!(c.max_structural_blocks, 8);
    assert_eq!(c.max_keywords_extracted, 10);
    assert_eq!(c.max_code_preview_chars, 4_000);
}

#[test]
fn pipeline_defaults_match_documented_values() {
    let c = PipelineSubsystemConfig::default();
    assert_eq!(c.speculative_k_candidates, 3);
    assert_eq!(c.speculative_base_temperature, 0.5);
    assert_eq!(c.speculative_temperature_step, 0.5);
    assert_eq!(c.speculative_base_tau, 0.45);
    assert_eq!(c.speculative_ratio_penalty, 0.15);
    assert_eq!(c.calibrator_base_tau, 0.45);
    assert_eq!(c.calibrator_target_error_rate, 0.05);
    assert_eq!(c.calibrator_window_size, 50);
    assert_eq!(c.calibrator_gain, 2.0);
    assert_eq!(c.calibrator_tool_success_weight, 0.3);
    assert_eq!(c.integrity_fallback_threshold, 0.8);
    assert_eq!(c.recent_blocks_always_keep, 3);
}

#[test]
fn swarm_defaults_match_documented_values() {
    let c = SwarmSubsystemConfig::default();
    assert_eq!(c.default_max_agents, 0);
    assert_eq!(c.default_timeout_secs, 600);
    assert_eq!(c.default_max_fix_attempts, 3);
    assert_eq!(c.default_subgraph_depth, 3);
    assert_eq!(c.judge_max_rounds, 3);
    assert_eq!(c.judge_nash_tolerance, 0.01);
    assert_eq!(c.judge_top_k_for_refinement, 2);
    assert_eq!(c.judge_max_consecutive_regressions, 2);
    assert_eq!(c.judge_regression_threshold, 0.01);
    assert_eq!(c.judge_max_prompt_tokens, 1_024);
}

#[test]
fn providers_defaults_match_documented_values() {
    let c = ProvidersSubsystemConfig::default();
    assert_eq!(c.gumroad_request_timeout_secs, 30);
    assert_eq!(c.smart_router_cost_ceiling_usd, 0.05);
    assert_eq!(c.smart_router_latency_capacity, 64);
    assert_eq!(c.smart_router_default_latency_ms, 2_000);
    assert_eq!(c.smart_router_p95_latency_ms, 5_000);
    assert_eq!(c.retry_max_retries, 3);
    assert_eq!(c.retry_base_delay_ms, 500);
    assert_eq!(c.retry_max_delay_ms, 30_000);
    assert_eq!(c.retry_jitter, 0.15);
    assert_eq!(c.multi_provider_daily_budget_usd, 0.0);
}

#[test]
fn partial_json_at_the_top_level_merges_with_defaults() {
    // The .irvin.json loader relies on serde's struct level default so
    // that a user can override a single subsystem without restating the
    // others. This test pins that behavior against the default values
    // that the rest of this file documents.
    let json = r#"{"lsp": {"request_timeout_ms": 1234}}"#;
    let parsed: SubsystemsConfig =
        serde_json::from_str(json).expect("partial JSON must deserialize");

    assert_eq!(parsed.lsp.request_timeout_ms, 1234);
    assert_eq!(
        parsed.lsp.health_check_interval_ms,
        LspSubsystemConfig::default().health_check_interval_ms
    );
    assert_eq!(
        parsed.healer.default_max_attempts,
        HealerSubsystemConfig::default().default_max_attempts
    );
    assert_eq!(
        parsed.providers.retry_max_retries,
        ProvidersSubsystemConfig::default().retry_max_retries
    );
}

#[test]
fn partial_json_inside_a_subsystem_merges_with_that_subsystems_defaults() {
    let json = r#"{"lsp": {"request_timeout_ms": 1, "init_timeout_ms": 2}}"#;
    let parsed: SubsystemsConfig =
        serde_json::from_str(json).expect("partial nested JSON must deserialize");

    assert_eq!(parsed.lsp.request_timeout_ms, 1);
    assert_eq!(parsed.lsp.init_timeout_ms, 2);
    assert_eq!(
        parsed.lsp.spawn_timeout_ms,
        LspSubsystemConfig::default().spawn_timeout_ms
    );
    assert_eq!(
        parsed.lsp.cache_max_entries,
        LspSubsystemConfig::default().cache_max_entries
    );
    assert_eq!(
        parsed.lsp.enricher_concurrency_limit,
        LspSubsystemConfig::default().enricher_concurrency_limit
    );
}

#[test]
fn every_subsystem_can_be_overridden_independently() {
    // The struct level serde(default) attribute promises that any subset
    // of the aggregate can be supplied. This test walks every subsystem
    // to make sure the promise holds for each one and not just for the
    // few that other tests happen to cover.
    let cases: &[(&str, fn(&SubsystemsConfig) -> bool)] = &[
        (
            r#"{"healer":{"default_max_attempts":9}}"#,
            |c| c.healer.default_max_attempts == 9,
        ),
        (
            r#"{"planner":{"max_subplan_depth":7}}"#,
            |c| c.planner.max_subplan_depth == 7,
        ),
        (
            r#"{"historian":{"search_top_k":99}}"#,
            |c| c.historian.search_top_k == 99,
        ),
        (
            r#"{"search":{"default_top_k":42}}"#,
            |c| c.search.default_top_k == 42,
        ),
        (
            r#"{"memory":{"max_memories":77}}"#,
            |c| c.memory.max_memories == 77,
        ),
        (
            r#"{"background":{"shutdown_drain_timeout_secs":11}}"#,
            |c| c.background.shutdown_drain_timeout_secs == 11,
        ),
        (
            r#"{"circuit_breaker":{"llm":{"failure_threshold":13}}}"#,
            |c| c.circuit_breaker.llm.failure_threshold == 13,
        ),
        (
            r#"{"git":{"auto_init":true}}"#,
            |c| c.git.auto_init,
        ),
        (
            r#"{"github":{"jwt_lifetime_secs":300}}"#,
            |c| c.github.jwt_lifetime_secs == 300,
        ),
        (
            r#"{"prompt":{"max_diff_lines":33}}"#,
            |c| c.prompt.max_diff_lines == 33,
        ),
        (
            r#"{"pipeline":{"speculative_k_candidates":7}}"#,
            |c| c.pipeline.speculative_k_candidates == 7,
        ),
        (
            r#"{"swarm":{"judge_max_rounds":5}}"#,
            |c| c.swarm.judge_max_rounds == 5,
        ),
        (
            r#"{"providers":{"retry_max_retries":9}}"#,
            |c| c.providers.retry_max_retries == 9,
        ),
        (
            r#"{"sandbox":{"disabled":true}}"#,
            |c| c.sandbox.disabled,
        ),
    ];

    for (json, predicate) in cases {
        let parsed: SubsystemsConfig =
            serde_json::from_str(json).expect("partial payload must deserialize");
        assert!(
            predicate(&parsed),
            "override for payload {json} did not take effect"
        );
    }
}

#[test]
fn unknown_top_level_keys_are_ignored_for_forward_compatibility() {
    // A configuration file written by a newer version of the binary may
    // contain a subsystem that the current binary does not know about.
    // Serde's default behavior is to ignore unknown fields, which means
    // an old binary can read a new configuration file without failing.
    // This test pins that behavior because a future change that adds
    // `deny_unknown_fields` would be a silent compatibility break.
    let json = r#"{
        "lsp": {"request_timeout_ms": 1000},
        "future_subsystem": {"enabled": true}
    }"#;
    let parsed: SubsystemsConfig =
        serde_json::from_str(json).expect("unknown top-level keys must be ignored");
    assert_eq!(parsed.lsp.request_timeout_ms, 1000);
}

#[test]
fn unknown_nested_keys_are_ignored_for_forward_compatibility() {
    let json = r#"{
        "lsp": {
            "request_timeout_ms": 1000,
            "future_field_added_later": 42
        }
    }"#;
    let parsed: SubsystemsConfig =
        serde_json::from_str(json).expect("unknown nested keys must be ignored");
    assert_eq!(parsed.lsp.request_timeout_ms, 1000);
}

#[test]
fn wrong_type_for_a_known_field_is_rejected() {
    // A typo that produces a value of the wrong type must fail loudly
    // rather than silently fall back to the default. This is the
    // complement of the previous test: unknown keys are ignored, but
    // known keys with the wrong type are rejected.
    let json = r#"{"lsp": {"request_timeout_ms": "not a number"}}"#;
    let result: Result<SubsystemsConfig, _> = serde_json::from_str(json);
    assert!(
        result.is_err(),
        "a string in a numeric field must be rejected"
    );
}

#[test]
fn negative_value_in_an_unsigned_field_is_rejected() {
    let json = r#"{"lsp": {"request_timeout_ms": -1}}"#;
    let result: Result<SubsystemsConfig, _> = serde_json::from_str(json);
    assert!(
        result.is_err(),
        "a negative value in a u64 field must be rejected"
    );
}

#[test]
fn default_configuration_passes_validation() {
    SubsystemsConfig::default()
        .validate()
        .expect("the shipped defaults must pass their own validation");
}

#[test]
fn json_roundtrip_is_lossless_for_the_whole_configuration() {
    // Comparing the full JSON on both sides of a round-trip catches any
    // field whose serialization does not deserialize back into the same
    // value. A previous version of this test compared a handful of
    // fields by hand and would have missed such a field.
    let original = SubsystemsConfig::default();
    let encoded =
        serde_json::to_string(&original).expect("serialization must not fail");
    let decoded: SubsystemsConfig =
        serde_json::from_str(&encoded).expect("deserialization must not fail");
    let reencoded =
        serde_json::to_string(&decoded).expect("re-serialization must not fail");
    assert_eq!(
        encoded, reencoded,
        "the serialized form changed after a round-trip"
    );
}

#[test]
fn serialization_is_deterministic() {
    // Two calls to the serializer with the same input must produce the
    // same bytes. This is a precondition for the snapshot test above
    // and for any downstream consumer that hashes the serialized form.
    let a = serde_json::to_string(&SubsystemsConfig::default())
        .expect("serialization must not fail");
    let b = serde_json::to_string(&SubsystemsConfig::default())
        .expect("serialization must not fail");
    assert_eq!(a, b);
}

#[test]
fn compact_json_fits_in_a_single_line() {
    // The engine reads the subsystem configuration from the
    // `IRVIN_SUBSYSTEMS_CONFIG` environment variable as a compact JSON
    // string. This test verifies that the compact serialization does
    // not contain newlines, which would break shell quoting.
    let compact = serde_json::to_string(&SubsystemsConfig::default())
        .expect("serialization must not fail");
    assert!(
        !compact.contains('\n'),
        "compact JSON must not contain newlines"
    );
    let round_tripped: SubsystemsConfig =
        serde_json::from_str(&compact).expect("compact JSON must round-trip");
    assert_eq!(
        serde_json::to_string(&round_tripped).unwrap(),
        compact,
        "compact JSON must survive a round-trip unchanged"
    );
}

#[test]
fn sandbox_defaults_match_documented_values() {
    let c = SandboxSubsystemConfig::default();
    assert!(!c.disabled);
    assert!(!c.allow_unsafe_fallback);
    assert_eq!(c.tmp_base, "/tmp");
    assert_eq!(c.default_max_memory_bytes, 2 * 1024 * 1024 * 1024);
    assert_eq!(c.default_max_processes, 64);
    assert_eq!(c.default_max_cpu_time_secs, 300);
}
