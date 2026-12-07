//! Configuration for each engine subsystem.
//!
//! The engine is composed of a set of independent subsystems, each with
//! its own tunables. This module collects those tunables into one struct
//! per subsystem and aggregates them under `SubsystemsConfig`, which is
//! what the engine actually reads. Every struct derives `Deserialize`
//! with the struct-level `serde(default)` attribute, which means a
//! partial JSON payload overrides only the fields it mentions and leaves
//! the rest at their built-in default. That is the mechanism the
//! workspace file `.irvin.json` relies on so users can override a single
//! value without restating the whole configuration.
//!
//! Every struct also derives `Serialize`, which is used by the
//! environment-variable loading path that encodes the effective
//! configuration as a JSON string. Field order and names are part of the
//! serialized representation and must not change without a schema
//! migration.
//!
//! Durations are stored as integer millisecond or second counts rather
//! than as `std::time::Duration` directly, because `Duration` does not
//! serialize to a human-friendly form and it interacts awkwardly with
//! environment variables. Accessor methods that return `Duration` are
//! provided for the fields that are consumed as durations by the engine.

use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Aggregate of every subsystem configuration. This is the struct the
/// engine actually reads during startup. A JSON document that only sets
/// one field, such as `{"lsp":{"request_timeout_ms":1234}}`, produces a
/// fully-populated configuration where every other field keeps its
/// default.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SubsystemsConfig {
    /// Language server pool: timeouts, restart policy, cache limits, and
    /// the concurrency ceiling for enrichment queries.
    pub lsp: LspSubsystemConfig,
    /// Self-healing loop: retry budget, verification command, rollback
    /// snapshot budget, and the sandbox ceilings applied to the
    /// verification run.
    pub healer: HealerSubsystemConfig,
    /// Planner: sub-plan nesting depth, shell command length and timeout
    /// limits, task retry budget, and the sandbox ceilings applied to
    /// shell commands.
    pub planner: PlannerSubsystemConfig,
    /// Historian: commit scan limits, symbol extraction cap, and the
    /// result count returned by a history search.
    pub historian: HistorianSubsystemConfig,
    /// Hybrid search index: BM25 posting caps, embedding concurrency,
    /// default fusion weights, and the HNSW graph parameters.
    pub search: SearchSubsystemConfig,
    /// Long-term memory indexer: capacity, default recall thresholds,
    /// and the default number of memories injected per request.
    pub memory: MemorySubsystemConfig,
    /// Background maintenance tasks: debounce windows, periodic
    /// intervals, and the shutdown drain timeout.
    pub background: BackgroundSubsystemConfig,
    /// Circuit breakers for Redis reads, Redis writes, LLM calls, and
    /// LSP requests.
    pub circuit_breaker: CircuitBreakerSubsystemConfig,
    /// Licensing
    #[serde(skip)]
    pub license: LicenseSubsystemConfig,
    /// Git integration: default remote, SSH key candidates, HTTPS
    /// credential environment variables, and fallback commit signature.
    pub git: GitSubsystemConfig,
    /// GitHub App integration: API base URL, keyring entry names for
    /// the App credentials, and the JWT lifetime.
    pub github: GitHubSubsystemConfig,
    /// Prompt budgets for diffs, related snippets, memories,
    /// structural blocks, keywords, and code previews.
    pub prompt: PromptSubsystemConfig,
    /// Compression pipeline: speculative pruning parameters, adaptive
    /// calibrator settings, and the integrity fallback threshold.
    pub pipeline: PipelineSubsystemConfig,
    /// Swarm orchestration: agent count, timeouts, fix attempt budget,
    /// subgraph depth, and tournament judge parameters.
    pub swarm: SwarmSubsystemConfig,
    /// LLM provider layer: Gumroad HTTP timeout, smart router cost and
    /// latency ceilings, and the retry policy for provider calls.
    pub providers: ProvidersSubsystemConfig,
    /// Sandbox isolation configuration. Single source of truth consumed
    /// by every executor that needs to build a `SandboxConfig`.
    pub sandbox: SandboxSubsystemConfig,
}

impl Default for SubsystemsConfig {
    fn default() -> Self {
        Self {
            lsp: LspSubsystemConfig::default(),
            healer: HealerSubsystemConfig::default(),
            planner: PlannerSubsystemConfig::default(),
            historian: HistorianSubsystemConfig::default(),
            search: SearchSubsystemConfig::default(),
            memory: MemorySubsystemConfig::default(),
            background: BackgroundSubsystemConfig::default(),
            circuit_breaker: CircuitBreakerSubsystemConfig::default(),
            license: LicenseSubsystemConfig::default(),
            git: GitSubsystemConfig::default(),
            github: GitHubSubsystemConfig::default(),
            prompt: PromptSubsystemConfig::default(),
            pipeline: PipelineSubsystemConfig::default(),
            swarm: SwarmSubsystemConfig::default(),
            providers: ProvidersSubsystemConfig::default(),
            sandbox: SandboxSubsystemConfig::default(),
        }
    }
}

/// Configuration for the language server pool. Covers per-request
/// timeouts, restart policy, the in-memory cache that mirrors diagnostics
/// and symbols, and the concurrency limit for enrichment queries that
/// run alongside the main pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LspSubsystemConfig {
    /// Deadline for a single LSP request such as hover or references.
    pub request_timeout_ms: u64,
    /// Interval between health probes that detect dead language servers.
    pub health_check_interval_ms: u64,
    /// Maximum number of automatic restarts before the pool marks the
    /// server as disabled and stops trying to respawn it.
    pub max_restarts: u32,
    /// Base for the exponential backoff applied between restarts. The
    /// actual delay doubles on each attempt up to the internal cap.
    pub restart_backoff_base_ms: u64,
    /// Deadline for the language server process to appear on the pipe
    /// after it has been spawned.
    pub spawn_timeout_ms: u64,
    /// Deadline for the initialize handshake to complete after the process
    /// is running.
    pub init_timeout_ms: u64,
    /// Upper bound on the number of files whose LSP data is kept in the
    /// in-memory cache at once.
    pub cache_max_entries: u64,
    /// Idle timeout after which a cached file's LSP data is evicted.
    pub cache_time_to_idle_secs: u64,
    /// Deadline for the hybrid resolver's query that combines LSP results
    /// with the code graph.
    pub hybrid_query_timeout_ms: u64,
    /// Deadline used by the context manager when it loads a file together
    /// with its structural subgraph.
    pub context_lsp_timeout_ms: u64,
    /// Deadline for the enrichment queries issued by the enricher during
    /// compression. Kept short because enrichment runs on the hot path.
    pub enricher_lsp_timeout_ms: u64,
    /// Maximum number of concurrent enrichment queries issued in parallel.
    pub enricher_concurrency_limit: usize,
}

impl Default for LspSubsystemConfig {
    fn default() -> Self {
        Self {
            request_timeout_ms: 5_000,
            health_check_interval_ms: 30_000,
            max_restarts: 3,
            restart_backoff_base_ms: 2_000,
            spawn_timeout_ms: 10_000,
            init_timeout_ms: 15_000,
            cache_max_entries: 5_000,
            cache_time_to_idle_secs: 300,
            hybrid_query_timeout_ms: 3_000,
            context_lsp_timeout_ms: 3_000,
            enricher_lsp_timeout_ms: 500,
            enricher_concurrency_limit: 10,
        }
    }
}

impl LspSubsystemConfig {
    /// Returns the per-request LSP timeout as a `Duration`.
    #[must_use]
    pub fn request_timeout(&self) -> Duration {
        Duration::from_millis(self.request_timeout_ms)
    }
    /// Returns the interval between health probes as a `Duration`.
    #[must_use]
    pub fn health_check_interval(&self) -> Duration {
        Duration::from_millis(self.health_check_interval_ms)
    }
    /// Returns the base restart backoff as a `Duration`.
    #[must_use]
    pub fn restart_backoff_base(&self) -> Duration {
        Duration::from_millis(self.restart_backoff_base_ms)
    }
    /// Returns the spawn timeout as a `Duration`.
    #[must_use]
    pub fn spawn_timeout(&self) -> Duration {
        Duration::from_millis(self.spawn_timeout_ms)
    }
    /// Returns the initialization handshake timeout as a `Duration`.
    #[must_use]
    pub fn init_timeout(&self) -> Duration {
        Duration::from_millis(self.init_timeout_ms)
    }
    /// Returns the hybrid resolver timeout as a `Duration`.
    #[must_use]
    pub fn hybrid_query_timeout(&self) -> Duration {
        Duration::from_millis(self.hybrid_query_timeout_ms)
    }
    /// Returns the context manager LSP timeout as a `Duration`.
    #[must_use]
    pub fn context_lsp_timeout(&self) -> Duration {
        Duration::from_millis(self.context_lsp_timeout_ms)
    }
    /// Returns the enricher LSP timeout as a `Duration`.
    #[must_use]
    pub fn enricher_lsp_timeout(&self) -> Duration {
        Duration::from_millis(self.enricher_lsp_timeout_ms)
    }
    /// Returns the cache idle timeout as a `Duration`.
    #[must_use]
    pub fn cache_time_to_idle(&self) -> Duration {
        Duration::from_secs(self.cache_time_to_idle_secs)
    }
}

/// Configuration for the self-healing loop that attempts to repair
/// compilation and test failures. Covers the retry budget, the command
/// used to verify a candidate fix, the snapshot that allows rollback,
/// and the sandbox limits applied to the verification run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HealerSubsystemConfig {
    /// Maximum number of fix attempts before the healer gives up and
    /// reports the failure.
    pub default_max_attempts: usize,
    /// Deadline for a single fix attempt including verification.
    pub attempt_timeout_secs: u64,
    /// Command run to decide whether a candidate fix resolved the error.
    /// The default assumes a Rust workspace; other languages should
    /// override this to `pytest`, `npm test`, and so on.
    pub verify_command: String,
    /// Upper bound on the total size of the pre-fix snapshot kept in
    /// memory for rollback. Files that do not fit in the budget are left
    /// without snapshot and cannot be rolled back automatically.
    pub snapshot_budget_bytes: u64,
    /// Truncation limit applied before storing a diff in the memory
    /// subsystem, so a large patch does not blow up the index.
    pub max_diff_storage_size: usize,
    /// Maximum number of fallback files inspected when the primary file
    /// identified by the stack trace cannot be read.
    pub max_fallback_files: usize,
    /// Maximum number of keywords extracted from an error message and fed
    /// to the code graph lookup.
    pub max_keywords: usize,
    /// Memory ceiling enforced on the sandbox that runs the verification
    /// command.
    pub sandbox_max_memory_bytes: u64,
    /// Process count ceiling enforced on the sandbox that runs the
    /// verification command.
    pub sandbox_max_processes: u64,
    /// When true, the sandbox grants network access to the verification
    /// command. Disabled by default because verification should be
    /// hermetic.
    pub sandbox_allow_network: bool,
}

impl Default for HealerSubsystemConfig {
    fn default() -> Self {
        Self {
            default_max_attempts: 3,
            attempt_timeout_secs: 300,
            verify_command: "cargo test".to_string(),
            snapshot_budget_bytes: 50 * 1024 * 1024,
            max_diff_storage_size: 8_192,
            max_fallback_files: 5,
            max_keywords: 10,
            sandbox_max_memory_bytes: 2 * 1024 * 1024 * 1024,
            sandbox_max_processes: 64,
            sandbox_allow_network: false,
        }
    }
}

/// Configuration for the planner that decomposes a goal into a directed
/// graph of tasks. Covers the depth limit on nested sub-plans, the shell
/// command length and timeout limits applied when a task runs a command,
/// and the sandbox ceilings for those commands.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PlannerSubsystemConfig {
    /// Maximum nesting depth for sub-plans. A sub-plan at this depth
    /// cannot itself contain another sub-plan task.
    pub max_subplan_depth: usize,
    /// Maximum length of a shell command accepted by the planner.
    /// Commands longer than this are rejected before execution.
    pub max_shell_command_length: usize,
    /// Default timeout for shell commands executed as part of a task.
    pub default_shell_timeout_secs: u64,
    /// Default timeout for the verification step that follows a task.
    pub default_verify_timeout_secs: u32,
    /// Maximum number of retries for a single task before it is marked
    /// as failed.
    pub max_task_retries: u32,
    /// Memory ceiling for the sandbox that runs shell commands.
    pub shell_sandbox_max_memory_bytes: u64,
    /// Process count ceiling for the sandbox that runs shell commands.
    pub shell_sandbox_max_processes: u64,
}

impl Default for PlannerSubsystemConfig {
    fn default() -> Self {
        Self {
            max_subplan_depth: 3,
            max_shell_command_length: 4_096,
            default_shell_timeout_secs: 60,
            default_verify_timeout_secs: 120,
            max_task_retries: 3,
            shell_sandbox_max_memory_bytes: 512 * 1024 * 1024,
            shell_sandbox_max_processes: 32,
        }
    }
}

/// Configuration for the historian that indexes Git history and serves
/// narrative queries over past commits.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HistorianSubsystemConfig {
    /// Maximum number of commits scanned in one indexing pass.
    pub max_commits_to_scan: usize,
    /// Maximum number of symbols extracted from a single commit message.
    pub max_symbols_per_commit: usize,
    /// Number of top results returned by a historian search.
    pub search_top_k: usize,
}

impl Default for HistorianSubsystemConfig {
    fn default() -> Self {
        Self {
            max_commits_to_scan: 5_000,
            max_symbols_per_commit: 10,
            search_top_k: 20,
        }
    }
}

/// Configuration for the hybrid search index that combines BM25 with
/// vector similarity.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchSubsystemConfig {
    /// Per-term cap on the BM25 posting list. When a term appears in more
    /// documents than this, the oldest entries are evicted to keep memory
    /// bounded.
    pub max_postings_per_term: usize,
    /// Number of embedding computations performed in parallel during a
    /// full index rebuild.
    pub embedding_concurrency: usize,
    /// Default number of results returned by a search when the caller
    /// does not specify one.
    pub default_top_k: usize,
    /// Default weight between BM25 and vector score in the fusion. Zero
    /// uses only vectors, one uses only BM25.
    pub default_alpha: f32,
    /// Default depth of the code-graph expansion performed for each
    /// result to build the surrounding context.
    pub default_depth: usize,
    /// Connectivity of the HNSW graph when the `hnsw` feature is enabled.
    pub hnsw_connectivity: usize,
    /// HNSW expansion factor applied during insertion.
    pub hnsw_expansion_add: usize,
    /// HNSW expansion factor applied during search.
    pub hnsw_expansion_search: usize,
}

impl Default for SearchSubsystemConfig {
    fn default() -> Self {
        Self {
            max_postings_per_term: 5_000,
            embedding_concurrency: 32,
            default_top_k: 10,
            default_alpha: 0.5,
            default_depth: 2,
            hnsw_connectivity: 16,
            hnsw_expansion_add: 200,
            hnsw_expansion_search: 200,
        }
    }
}

/// Configuration for the long-term memory indexer and its recall policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MemorySubsystemConfig {
    /// Upper bound on the number of active memory entries kept in the
    /// index. When the limit is reached, least recently used entries are
    /// evicted.
    pub max_memories: usize,
    /// Default number of entries returned by a memory search.
    pub default_top_k: usize,
    /// Minimum confidence a memory must have to be returned by a default
    /// recall.
    pub default_recall_confidence: f32,
    /// Minimum importance a memory must have to be returned by a default
    /// recall.
    pub default_recall_importance: f32,
    /// Maximum age in days for a memory to be eligible for default recall.
    pub default_recall_max_age_days: i64,
    /// Maximum number of memories injected into a single LLM request when
    /// using default recall settings.
    pub default_recall_max_memories: usize,
}

impl Default for MemorySubsystemConfig {
    fn default() -> Self {
        Self {
            max_memories: 10_000,
            default_top_k: 10,
            default_recall_confidence: 0.5,
            default_recall_importance: 0.3,
            default_recall_max_age_days: 90,
            default_recall_max_memories: 10,
        }
    }
}

/// Configuration for the background tasks that run alongside the engine.
/// Each interval controls how often one of the periodic maintenance jobs
/// fires.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BackgroundSubsystemConfig {
    /// Debounce applied to file system events before the code graph is
    /// re-indexed.
    pub graph_debounce_secs: f64,
    /// Interval between memory compaction passes.
    pub memory_optimize_interval_secs: u64,
    /// Interval between search index rebuilds when the code graph is dirty.
    pub search_update_interval_secs: u64,
    /// Interval between guardian rule reloads from disk.
    pub rule_reload_interval_secs: u64,
    /// Interval between historian indexing passes.
    pub historian_index_interval_secs: u64,
    /// Maximum number of commits processed in a single historian tick.
    pub historian_max_commits_per_tick: usize,
    /// Interval between license subscription re-verifications against the
    /// remote provider.
    pub subscription_verify_interval_secs: u64,
    /// Delay before the first subscription verification. Prevents the
    /// engine from hitting the provider during startup burst.
    pub subscription_verify_initial_delay_secs: u64,
    /// Interval between policy integration passes that adjust the
    /// compression calibrator based on accumulated rejections.
    pub policy_integrate_interval_secs: u64,
    /// Maximum time the engine waits for background tasks to finish during
    /// shutdown before it aborts them.
    pub shutdown_drain_timeout_secs: u64,
}

impl Default for BackgroundSubsystemConfig {
    fn default() -> Self {
        Self {
            graph_debounce_secs: 1.5,
            memory_optimize_interval_secs: 600,
            search_update_interval_secs: 300,
            rule_reload_interval_secs: 300,
            historian_index_interval_secs: 5,
            historian_max_commits_per_tick: 5_000,
            subscription_verify_interval_secs: 12 * 60 * 60,
            subscription_verify_initial_delay_secs: 30,
            policy_integrate_interval_secs: 3_600,
            shutdown_drain_timeout_secs: 5,
        }
    }
}

/// Configuration for the four circuit breakers the engine maintains. Each
/// breaker protects a different dependency and therefore has its own
/// thresholds.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CircuitBreakerSubsystemConfig {
    /// Breaker protecting reads from the Redis backend.
    pub redis_read: CircuitBreakerEntryConfig,
    /// Breaker protecting writes to the Redis backend.
    pub redis_write: CircuitBreakerEntryConfig,
    /// Breaker protecting calls to the LLM provider.
    pub llm: CircuitBreakerEntryConfig,
    /// Breaker protecting calls to language servers.
    pub lsp: CircuitBreakerEntryConfig,
}

impl Default for CircuitBreakerSubsystemConfig {
    fn default() -> Self {
        Self {
            redis_read: CircuitBreakerEntryConfig {
                failure_threshold: 5,
                timeout_window_secs: 30,
                retry_timeout_secs: 60,
                half_open_max_attempts: 1,
            },
            redis_write: CircuitBreakerEntryConfig {
                failure_threshold: 3,
                timeout_window_secs: 30,
                retry_timeout_secs: 120,
                half_open_max_attempts: 1,
            },
            llm: CircuitBreakerEntryConfig {
                failure_threshold: 3,
                timeout_window_secs: 60,
                retry_timeout_secs: 120,
                half_open_max_attempts: 1,
            },
            lsp: CircuitBreakerEntryConfig {
                failure_threshold: 5,
                timeout_window_secs: 30,
                retry_timeout_secs: 60,
                half_open_max_attempts: 1,
            },
        }
    }
}

/// Configuration for a single circuit breaker.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CircuitBreakerEntryConfig {
    /// Number of consecutive failures inside the timeout window that
    /// trips the breaker to the open state.
    pub failure_threshold: u32,
    /// Sliding window over which failures are counted.
    pub timeout_window_secs: u64,
    /// How long the breaker stays open before it moves to half-open and
    /// allows a probe request through.
    pub retry_timeout_secs: u64,
    /// Number of probe requests allowed while the breaker is half-open.
    /// A single successful probe closes the breaker.
    pub half_open_max_attempts: u32,
}

impl Default for CircuitBreakerEntryConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 5,
            timeout_window_secs: 30,
            retry_timeout_secs: 60,
            half_open_max_attempts: 1,
        }
    }
}

impl CircuitBreakerEntryConfig {
    /// Returns the sliding failure window as a `Duration`.
    #[must_use]
    pub fn timeout_window(&self) -> Duration {
        Duration::from_secs(self.timeout_window_secs)
    }
    /// Returns the open-state duration as a `Duration`.
    #[must_use]
    pub fn retry_timeout(&self) -> Duration {
        Duration::from_secs(self.retry_timeout_secs)
    }
}

/// Configuration for the licensing subsystem. Covers the premium request
/// quota, the trial period, the degraded behavior when the trial expires
/// or when the process runs in a Docker container without a persistent
/// volume, and the timeout that guards the rate limit state file lock.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LicenseSubsystemConfig {
    /// Number of premium requests a user may make per day.
    pub daily_premium_limit: u32,
    /// Maximum number of concurrent engine instances allowed under a
    /// single license.
    pub max_concurrent_instances: usize,
    /// Duration of the trial period in hours.
    pub trial_duration_hours: i64,
    /// Maximum number of trial interactions before the trial ends.
    pub trial_interaction_limit: u32,
    /// Iteration ceiling applied to loops once the trial has expired and
    /// the engine is in degraded mode.
    pub degraded_max_iterations: usize,
    /// Daily premium limit applied when the process runs in Docker
    /// without a properly mounted machine identifier.
    pub docker_degraded_limit: u32,
    /// Interaction ceiling applied to the trial when the process runs in
    /// Docker.
    pub docker_trial_limit: u64,
    /// Number of grace period attempts granted when a subscription
    /// payment fails before the license is fully revoked.
    pub max_grace_attempts: u32,
    /// Maximum time to wait when acquiring the rate limit state file
    /// lock, in milliseconds.
    pub rate_limit_lock_timeout_ms: u64,
}

impl Default for LicenseSubsystemConfig {
    fn default() -> Self {
        Self {
            daily_premium_limit: 200,
            max_concurrent_instances: 5,
            trial_duration_hours: 336,
            trial_interaction_limit: 100_000,
            degraded_max_iterations: 25,
            docker_degraded_limit: 10,
            docker_trial_limit: 1_000,
            max_grace_attempts: 3,
            rate_limit_lock_timeout_ms: 2_000,
        }
    }
}

impl LicenseSubsystemConfig {
    /// Configuration for the free tier.
    ///
    /// This is the same as `Default::default()` and exists as a named
    /// constructor so callers can be explicit about which tier they are
    /// building.
    #[must_use]
    pub fn free_tier() -> Self {
        Self::default()
    }

    /// Configuration for the Pro tier.
    ///
    /// Pro users get a much higher daily quota, more concurrent instances,
    /// and a larger interaction budget during the trial period. The trial
    /// duration itself is unchanged because it only applies to users who
    /// have not yet activated a paid license.
    #[must_use]
    pub fn pro_tier() -> Self {
        Self {
            daily_premium_limit: 5_000,
            max_concurrent_instances: 20,
            trial_duration_hours: 336,
            trial_interaction_limit: 1_000_000,
            degraded_max_iterations: 100,
            docker_degraded_limit: 100,
            docker_trial_limit: 10_000,
            max_grace_attempts: 5,
            rate_limit_lock_timeout_ms: 2_000,
        }
    }

    /// Configuration for the Enterprise tier.
    ///
    /// Enterprise users have no meaningful daily quota and no meaningful
    /// interaction limit. The values are set to the maximum the types can
    /// represent so downstream code that multiplies or divides by them
    /// still behaves sensibly.
    #[must_use]
    pub fn enterprise_tier() -> Self {
        Self {
            daily_premium_limit: u32::MAX,
            max_concurrent_instances: 100,
            trial_duration_hours: 336,
            trial_interaction_limit: u32::MAX,
            degraded_max_iterations: 1_000,
            docker_degraded_limit: 1_000,
            docker_trial_limit: 100_000,
            max_grace_attempts: 10,
            rate_limit_lock_timeout_ms: 2_000,
        }
    }
}



/// Configuration for the Git integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GitSubsystemConfig {
    /// Name of the default remote when a push or fetch does not name one
    /// explicitly.
    pub default_remote: String,
    /// Candidate SSH key file names looked up in `~/.ssh` when
    /// authenticating over SSH.
    pub ssh_key_names: Vec<String>,
    /// Environment variable that carries the HTTPS username for Git.
    pub git_username_env: String,
    /// Environment variable that carries the HTTPS password or token.
    pub git_password_env: String,
    /// When true, the engine initializes a repository in the workspace if
    /// none exists.
    pub auto_init: bool,
    /// Fallback author name used when Git cannot derive one from the
    /// environment.
    pub default_signature_name: String,
    /// Fallback author email used when Git cannot derive one.
    pub default_signature_email: String,
}

impl Default for GitSubsystemConfig {
    fn default() -> Self {
        Self {
            default_remote: "origin".to_string(),
            ssh_key_names: vec![
                "id_ed25519".to_string(),
                "id_rsa".to_string(),
                "id_ecdsa".to_string(),
                "id_dsa".to_string(),
            ],
            git_username_env: "GIT_USERNAME".to_string(),
            git_password_env: "GIT_PASSWORD".to_string(),
            auto_init: false,
            default_signature_name: "Irvin User".to_string(),
            default_signature_email: "user@irvin.ai".to_string(),
        }
    }
}

/// Configuration for the GitHub App integration. The key names identify
/// where in the secret store the App credentials and the target
/// repository are kept.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GitHubSubsystemConfig {
    /// Base URL for the GitHub API. Overridden when targeting GitHub
    /// Enterprise or a compatible proxy.
    pub api_base_url: String,
    /// Service name used when storing credentials in the OS keyring.
    pub service_name: String,
    /// Keyring entry that holds the GitHub App identifier.
    pub app_id_key: String,
    /// Keyring entry that holds the installation identifier.
    pub installation_id_key: String,
    /// Keyring entry that holds the App private key.
    pub private_key_key: String,
    /// Keyring entry that holds the default repository owner.
    pub owner_key: String,
    /// Keyring entry that holds the default repository name.
    pub repo_key: String,
    /// Lifetime of the JWT issued to authenticate as the GitHub App
    /// before exchanging it for an installation token.
    pub jwt_lifetime_secs: u64,
}

impl Default for GitHubSubsystemConfig {
    fn default() -> Self {
        Self {
            api_base_url: "https://api.github.com".to_string(),
            service_name: "irvin".to_string(),
            app_id_key: "github_app_id".to_string(),
            installation_id_key: "github_installation_id".to_string(),
            private_key_key: "github_private_key".to_string(),
            owner_key: "github_owner".to_string(),
            repo_key: "github_repo".to_string(),
            jwt_lifetime_secs: 600,
        }
    }
}

/// Budgets applied when building prompts for the LLM. The limits are
/// enforced before the request is sent so a large repository cannot
/// produce a prompt that exceeds the model's context window.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PromptSubsystemConfig {
    /// Maximum number of diff lines included in a prompt.
    pub max_diff_lines: usize,
    /// Maximum number of related snippets from the code graph.
    pub max_related_snippets: usize,
    /// Maximum number of memories injected into a prompt.
    pub max_memories: usize,
    /// Maximum number of structural blocks injected into a prompt.
    pub max_structural_blocks: usize,
    /// Maximum number of keywords extracted from the instruction.
    pub max_keywords_extracted: usize,
    /// Maximum number of characters from a file previewed in a prompt.
    pub max_code_preview_chars: usize,
}

impl Default for PromptSubsystemConfig {
    fn default() -> Self {
        Self {
            max_diff_lines: 200,
            max_related_snippets: 5,
            max_memories: 5,
            max_structural_blocks: 8,
            max_keywords_extracted: 10,
            max_code_preview_chars: 4_000,
        }
    }
}

/// Configuration for the compression pipeline. Covers speculative pruning
/// during compression, the adaptive calibrator that adjusts the
/// compression threshold based on observed outcomes, and the fallback
/// threshold below which a compression is discarded in favor of the
/// original context.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineSubsystemConfig {
    /// Number of candidate masks generated for speculative selection.
    pub speculative_k_candidates: usize,
    /// Base sampling temperature used to generate speculative candidates.
    pub speculative_base_temperature: f32,
    /// Amount by which the temperature increases between candidates.
    pub speculative_temperature_step: f32,
    /// Base survival threshold used when evaluating a candidate mask.
    pub speculative_base_tau: f32,
    /// Penalty subtracted from a candidate's score when its compression
    /// ratio is above the acceptable ceiling.
    pub speculative_ratio_penalty: f32,
    /// Base threshold used by the adaptive calibrator.
    pub calibrator_base_tau: f32,
    /// Target error rate the calibrator aims to maintain.
    pub calibrator_target_error_rate: f32,
    /// Number of recent outcomes the calibrator averages over.
    pub calibrator_window_size: usize,
    /// Multiplier applied to the calibrator's error rate adjustment.
    pub calibrator_gain: f32,
    /// Weight given to tool success rate when the calibrator computes its
    /// adjustment.
    pub calibrator_tool_success_weight: f32,
    /// Integrity score below which a compression is discarded and the
    /// original context is used instead.
    pub integrity_fallback_threshold: f32,
    /// Number of trailing blocks that are never compressed, so the most
    /// recent context is always preserved verbatim.
    pub recent_blocks_always_keep: usize,
    /// Token Limit
    pub speculative_truncation_token_limit: Option<usize>,
}

impl Default for PipelineSubsystemConfig {
    fn default() -> Self {
        Self {
            speculative_k_candidates: 3,
            speculative_base_temperature: 0.5,
            speculative_temperature_step: 0.5,
            speculative_base_tau: 0.45,
            speculative_ratio_penalty: 0.15,
            calibrator_base_tau: 0.45,
            calibrator_target_error_rate: 0.05,
            calibrator_window_size: 50,
            calibrator_gain: 2.0,
            calibrator_tool_success_weight: 0.3,
            integrity_fallback_threshold: 0.80,
            recent_blocks_always_keep: 3,
            speculative_truncation_token_limit: None,
        }
    }
}

/// Configuration for the swarm subsystem. Covers the default agent
/// count, the overall timeout, the fix attempt budget, the depth of the
/// per-agent subgraph, and the tournament judge parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SwarmSubsystemConfig {
    /// Default maximum number of agents. A value of zero is treated as
    /// "size automatically from the available parallelism" by the swarm
    /// configuration, which is why zero is the shipped default.
    pub default_max_agents: usize,
    /// Overall wall-clock timeout for a swarm run.
    pub default_timeout_secs: u64,
    /// Default number of fix attempts when a swarm agent's changes fail
    /// verification.
    pub default_max_fix_attempts: u32,
    /// Depth of the code graph expansion applied when assigning context
    /// to each agent.
    pub default_subgraph_depth: usize,
    /// Maximum number of tournament rounds.
    pub judge_max_rounds: usize,
    /// Convergence tolerance for the payoff delta between rounds. A delta
    /// below this value is treated as a Nash equilibrium.
    pub judge_nash_tolerance: f64,
    /// Number of top candidates that receive a refinement directive
    /// between rounds.
    pub judge_top_k_for_refinement: usize,
    /// Number of consecutive regressions tolerated before the tournament
    /// aborts its refinement phase.
    pub judge_max_consecutive_regressions: usize,
    /// Minimum relative quality drop that counts as a regression.
    pub judge_regression_threshold: f64,
    /// Maximum size of the prompt sent to the LLM judge.
    pub judge_max_prompt_tokens: usize,
}

impl Default for SwarmSubsystemConfig {
    fn default() -> Self {
        Self {
            default_max_agents: 0,
            default_timeout_secs: 600,
            default_max_fix_attempts: 3,
            default_subgraph_depth: 3,
            judge_max_rounds: 3,
            judge_nash_tolerance: 0.01,
            judge_top_k_for_refinement: 2,
            judge_max_consecutive_regressions: 2,
            judge_regression_threshold: 0.01,
            judge_max_prompt_tokens: 1_024,
        }
    }
}

/// Configuration for the LLM provider layer. Covers the HTTP request
/// timeout used when talking to Gumroad, the cost and latency ceilings
/// used by the smart router, and the retry policy applied to provider
/// calls.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProvidersSubsystemConfig {
    /// HTTP request timeout for calls to the Gumroad licensing API.
    pub gumroad_request_timeout_secs: u64,
    /// Maximum estimated cost in US dollars for a single request. The
    /// smart router rejects providers whose expected cost exceeds this
    /// value.
    pub smart_router_cost_ceiling_usd: f64,
    /// Number of latency samples the smart router keeps per provider.
    pub smart_router_latency_capacity: usize,
    /// Latency assumed for a provider that has no samples yet.
    pub smart_router_default_latency_ms: u64,
    /// Latency assumed for a provider whose p95 is not yet observed.
    pub smart_router_p95_latency_ms: u64,
    /// Maximum number of retry attempts for a failed provider call.
    pub retry_max_retries: u32,
    /// Base delay for the exponential retry backoff.
    pub retry_base_delay_ms: u64,
    /// Upper bound on the retry backoff delay.
    pub retry_max_delay_ms: u64,
    /// Fraction of the backoff delay that is randomized to avoid
    /// synchronized retries across clients.
    pub retry_jitter: f64,
    /// Optional session-level budget in US dollars. A value of zero
    /// disables the budget check.
    pub multi_provider_daily_budget_usd: f64,
}

impl Default for ProvidersSubsystemConfig {
    fn default() -> Self {
        Self {
            gumroad_request_timeout_secs: 30,
            smart_router_cost_ceiling_usd: 0.05,
            smart_router_latency_capacity: 64,
            smart_router_default_latency_ms: 2_000,
            smart_router_p95_latency_ms: 5_000,
            retry_max_retries: 3,
            retry_base_delay_ms: 500,
            retry_max_delay_ms: 30_000,
            retry_jitter: 0.15,
            multi_provider_daily_budget_usd: 0.0,
        }
    }
}

impl ProvidersSubsystemConfig {
    /// Returns the Gumroad request timeout as a `Duration`.
    #[must_use]
    pub fn gumroad_request_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.gumroad_request_timeout_secs)
    }
    /// Returns the retry base delay as a `Duration`.
    #[must_use]
    pub fn retry_base_delay(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.retry_base_delay_ms)
    }
    /// Returns the retry maximum delay as a `Duration`.
    #[must_use]
    pub fn retry_max_delay(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.retry_max_delay_ms)
    }
    /// Returns the assumed default latency as a `Duration`.
    #[must_use]
    pub fn smart_router_default_latency(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.smart_router_default_latency_ms)
    }
    /// Returns the assumed p95 latency as a `Duration`.
    #[must_use]
    pub fn smart_router_p95_latency(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.smart_router_p95_latency_ms)
    }
}

/// Sandbox isolation configuration. This is the single source of truth
/// consumed by the engine, healer, loops and planner subsystems when they
/// need to build a `SandboxConfig`. Reading `IRVIN_SANDBOX_DISABLED` from
/// the process environment anywhere else is forbidden by convention.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SandboxSubsystemConfig {
    /// When true, every executor bypasses all sandbox isolation and runs
    /// commands directly on the host. Intended for integration tests and
    /// environments where the operator has decided that sandboxing is not
    /// worth the overhead.
    pub disabled: bool,
    /// When true, the executor is allowed to fall back to the reduced
    /// isolation Tier 1 (setrlimit plus seccomp) when neither user
    /// namespaces nor `CAP_SYS_ADMIN` are available. When false, the
    /// executor returns a `KernelMissingFeature` error instead of running
    /// the command with weaker guarantees.
    pub allow_unsafe_fallback: bool,
    /// Base directory under which jail tmpfs roots are created. Each jail
    /// gets a UUID-suffixed subdirectory that is cleaned up on Drop.
    pub tmp_base: String,
    /// Default memory ceiling in bytes applied to every sandboxed command
    /// unless overridden by the caller (healer, planner, loops).
    pub default_max_memory_bytes: u64,
    /// Default process count ceiling applied to every sandboxed command
    /// unless overridden by the caller.
    pub default_max_processes: u64,
    /// Default CPU time ceiling in seconds applied to every sandboxed
    /// command unless overridden by the caller.
    pub default_max_cpu_time_secs: u64,
}

impl Default for SandboxSubsystemConfig {
    fn default() -> Self {
        Self {
            disabled: false,
            allow_unsafe_fallback: false,
            tmp_base: "/tmp".to_string(),
            default_max_memory_bytes: 2 * 1024 * 1024 * 1024,
            default_max_processes: 4_096,
            default_max_cpu_time_secs: 300,
        }
    }
}

impl SandboxSubsystemConfig {
    /// Builds a config by merging the default values with any overrides
    /// found in the process environment. This is the only place where
    /// `IRVIN_SANDBOX_DISABLED`, `IRVIN_SANDBOX_ALLOW_UNSAFE` and
    /// `IRVIN_SANDBOX_TMP_BASE` are read: every downstream consumer
    /// receives a fully-resolved struct.
    #[must_use]
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Some(v) = std::env::var("IRVIN_SANDBOX_DISABLED")
            .ok()
            .filter(|s| !s.trim().is_empty())
        {
            cfg.disabled = parse_env_bool(&v, cfg.disabled);
        }
        if let Some(v) = std::env::var("IRVIN_SANDBOX_ALLOW_UNSAFE")
            .ok()
            .filter(|s| !s.trim().is_empty())
        {
            cfg.allow_unsafe_fallback = parse_env_bool(&v, cfg.allow_unsafe_fallback);
        }
        if let Some(v) = std::env::var("IRVIN_SANDBOX_TMP_BASE")
            .ok()
            .filter(|s| !s.trim().is_empty())
        {
            cfg.tmp_base = v;
        }
        cfg
    }
}

fn parse_env_bool(value: &str, fallback: bool) -> bool {
    match value.trim().to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => fallback,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-trips a value through JSON by serializing, deserializing,
    /// and serializing again. The two JSON strings must be identical,
    /// which is a stronger check than comparing a handful of hand-picked
    /// fields because it fails on any field that does not survive the
    /// round-trip, not only on the ones a test author remembered to
    /// enumerate.
    fn assert_json_roundtrip_is_lossless<T>(value: &T)
    where
        T: serde::Serialize + serde::de::DeserializeOwned,
    {
        let first = serde_json::to_string(value).expect("serialize");
        let parsed: T = serde_json::from_str(&first).expect("deserialize");
        let second = serde_json::to_string(&parsed).expect("re-serialize");
        assert_eq!(
            first, second,
            "JSON representation changed after a round-trip"
        );
    }

    #[test]
    fn default_subsystems_config_validates() {
        SubsystemsConfig::default()
            .validate()
            .expect("the shipped defaults must validate");
    }

    #[test]
    fn serde_roundtrip_is_lossless_for_the_whole_configuration() {
        assert_json_roundtrip_is_lossless(&SubsystemsConfig::default());
    }

    #[test]
    fn serde_roundtrip_is_lossless_for_every_subsystem_individually() {
        // Guards against a future field that has a custom serializer
        // whose output does not deserialize back into the same value,
        // even when the top-level aggregate happens to hide the problem.
        assert_json_roundtrip_is_lossless(&LspSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&HealerSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&PlannerSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&HistorianSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&SearchSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&MemorySubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&BackgroundSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&CircuitBreakerSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&CircuitBreakerEntryConfig::default());
        assert_json_roundtrip_is_lossless(&LicenseSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&GitSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&GitHubSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&PromptSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&PipelineSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&SwarmSubsystemConfig::default());
        assert_json_roundtrip_is_lossless(&ProvidersSubsystemConfig::default());
    }

    #[test]
    fn partial_json_overrides_a_single_field_and_keeps_the_rest() {
        let json = r#"{"lsp":{"request_timeout_ms":1234}}"#;
        let parsed: SubsystemsConfig = serde_json::from_str(json).expect("deserialize");

        assert_eq!(parsed.lsp.request_timeout_ms, 1234);
        assert_eq!(
            parsed.lsp.health_check_interval_ms,
            LspSubsystemConfig::default().health_check_interval_ms
        );
        assert_eq!(
            parsed.healer.default_max_attempts,
            HealerSubsystemConfig::default().default_max_attempts
        );
    }

    #[test]
    fn every_subsystem_can_be_overridden_independently() {
        // The struct-level serde(default) attribute promises that any
        // subset of the aggregate can be supplied. This test pins that
        // promise by overriding one subsystem per payload and verifying
        // the others remain at their defaults.
        let cases: &[(&str, fn(&SubsystemsConfig) -> bool)] = &[
            (
                r#"{"healer":{"default_max_attempts":9}}"#,
                |c: &SubsystemsConfig| c.healer.default_max_attempts == 9,
            ),
            (
                r#"{"planner":{"max_subplan_depth":7}}"#,
                |c: &SubsystemsConfig| c.planner.max_subplan_depth == 7,
            ),
            (
                r#"{"historian":{"search_top_k":99}}"#,
                |c: &SubsystemsConfig| c.historian.search_top_k == 99,
            ),
            (
                r#"{"search":{"default_top_k":42}}"#,
                |c: &SubsystemsConfig| c.search.default_top_k == 42,
            ),
            (
                r#"{"memory":{"max_memories":77}}"#,
                |c: &SubsystemsConfig| c.memory.max_memories == 77,
            ),
            (
                r#"{"background":{"shutdown_drain_timeout_secs":11}}"#,
                |c: &SubsystemsConfig| c.background.shutdown_drain_timeout_secs == 11,
            ),
            (
                r#"{"git":{"auto_init":true}}"#,
                |c: &SubsystemsConfig| c.git.auto_init,
            ),
            (
                r#"{"github":{"jwt_lifetime_secs":300}}"#,
                |c: &SubsystemsConfig| c.github.jwt_lifetime_secs == 300,
            ),
            (
                r#"{"prompt":{"max_diff_lines":33}}"#,
                |c: &SubsystemsConfig| c.prompt.max_diff_lines == 33,
            ),
            (
                r#"{"pipeline":{"speculative_k_candidates":7}}"#,
                |c: &SubsystemsConfig| c.pipeline.speculative_k_candidates == 7,
            ),
            (
                r#"{"swarm":{"judge_max_rounds":5}}"#,
                |c: &SubsystemsConfig| c.swarm.judge_max_rounds == 5,
            ),
            (
                r#"{"providers":{"retry_max_retries":9}}"#,
                |c: &SubsystemsConfig| c.providers.retry_max_retries == 9,
            ),
        ];

        for (json, predicate) in cases {
            let parsed: SubsystemsConfig =
                serde_json::from_str(json).expect("deserialize partial payload");
            assert!(
                predicate(&parsed),
                "override for payload {json} did not take effect"
            );
        }
    }

    #[test]
    fn partial_json_inside_a_subsystem_keeps_that_subsystem_defaults_for_missing_fields() {
        let json = r#"{"lsp":{"request_timeout_ms":1,"init_timeout_ms":2}}"#;
        let parsed: SubsystemsConfig = serde_json::from_str(json).expect("deserialize");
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
    }

    #[test]
    fn duration_helpers_return_the_configured_values() {
        let c = LspSubsystemConfig::default();
        assert_eq!(c.request_timeout(), Duration::from_millis(5_000));
        assert_eq!(c.health_check_interval(), Duration::from_millis(30_000));
        assert_eq!(c.restart_backoff_base(), Duration::from_millis(2_000));
        assert_eq!(c.spawn_timeout(), Duration::from_millis(10_000));
        assert_eq!(c.init_timeout(), Duration::from_millis(15_000));
        assert_eq!(c.hybrid_query_timeout(), Duration::from_millis(3_000));
        assert_eq!(c.context_lsp_timeout(), Duration::from_millis(3_000));
        assert_eq!(c.enricher_lsp_timeout(), Duration::from_millis(500));
        assert_eq!(c.cache_time_to_idle(), Duration::from_secs(300));

        let cb = CircuitBreakerEntryConfig::default();
        assert_eq!(cb.timeout_window(), Duration::from_secs(30));
        assert_eq!(cb.retry_timeout(), Duration::from_secs(60));

        let p = ProvidersSubsystemConfig::default();
        assert_eq!(p.gumroad_request_timeout(), Duration::from_secs(30));
        assert_eq!(p.retry_base_delay(), Duration::from_millis(500));
        assert_eq!(p.retry_max_delay(), Duration::from_millis(30_000));
        assert_eq!(p.smart_router_default_latency(), Duration::from_millis(2_000));
        assert_eq!(p.smart_router_p95_latency(), Duration::from_millis(5_000));
    }

    #[test]
    fn duration_helpers_track_overridden_values() {
        // The helpers must read from the current struct instance and not
        // from the defaults, otherwise a user who overrides
        // request_timeout_ms would still get the default duration back.
        let mut c = LspSubsystemConfig::default();
        c.request_timeout_ms = 12_345;
        assert_eq!(c.request_timeout(), Duration::from_millis(12_345));

        let mut cb = CircuitBreakerEntryConfig::default();
        cb.timeout_window_secs = 7;
        cb.retry_timeout_secs = 21;
        assert_eq!(cb.timeout_window(), Duration::from_secs(7));
        assert_eq!(cb.retry_timeout(), Duration::from_secs(21));

        let mut p = ProvidersSubsystemConfig::default();
        p.retry_base_delay_ms = 42;
        p.retry_max_delay_ms = 99;
        assert_eq!(p.retry_base_delay(), Duration::from_millis(42));
        assert_eq!(p.retry_max_delay(), Duration::from_millis(99));
    }

    #[test]
    fn explicit_default_values_are_stable_across_a_round_trip() {
        // The exact default values are a matter of contract and are
        // pinned by the compatibility test suite. This test only guards
        // that the Default impl and the serde default agree with each
        // other, which the previous two could not catch if the struct
        // ever gained a #[serde(default = "...")] field attribute.
        let from_default = SubsystemsConfig::default();
        let from_empty_json: SubsystemsConfig =
            serde_json::from_str("{}").expect("empty JSON must deserialize to defaults");
        let a = serde_json::to_string(&from_default).unwrap();
        let b = serde_json::to_string(&from_empty_json).unwrap();
        assert_eq!(a, b);
    }

    /// Deserializes each subsystem from an empty JSON object and checks
    /// that the result equals the struct's own Default impl. This
    /// exercises the "field is absent, use default" branch that the
    /// derive generates for every field of every struct. A fully
    /// populated round-trip cannot reach that branch because every key
    /// is present in the payload.
    #[test]
    fn every_subsystem_deserializes_from_empty_json_to_its_default() {
        macro_rules! check_empty {
            ($ty:ty) => {{
                let from_empty: $ty = serde_json::from_str("{}")
                    .expect(concat!("empty JSON must deserialize into ", stringify!($ty)));
                let from_default = <$ty>::default();
                assert_eq!(
                    serde_json::to_string(&from_empty).unwrap(),
                    serde_json::to_string(&from_default).unwrap(),
                    concat!(stringify!($ty), ": empty JSON did not match Default")
                );
            }};
        }

        check_empty!(LspSubsystemConfig);
        check_empty!(HealerSubsystemConfig);
        check_empty!(PlannerSubsystemConfig);
        check_empty!(HistorianSubsystemConfig);
        check_empty!(SearchSubsystemConfig);
        check_empty!(MemorySubsystemConfig);
        check_empty!(BackgroundSubsystemConfig);
        check_empty!(CircuitBreakerSubsystemConfig);
        check_empty!(CircuitBreakerEntryConfig);
        check_empty!(LicenseSubsystemConfig);
        check_empty!(GitSubsystemConfig);
        check_empty!(GitHubSubsystemConfig);
        check_empty!(PromptSubsystemConfig);
        check_empty!(PipelineSubsystemConfig);
        check_empty!(SwarmSubsystemConfig);
        check_empty!(ProvidersSubsystemConfig);
        check_empty!(SandboxSubsystemConfig);
        check_empty!(SubsystemsConfig);
    }

    /// Deserializes a payload where every field is present. The
    /// round-trip through the default configuration exercises the "field
    /// is present, use the supplied value" branch of the derive for
    /// every field of every struct. Together with the empty-object test
    /// above this covers both arms of the Option::unwrap_or_default call
    /// the derive generates per field.
    #[test]
    fn every_field_present_branch_is_reached_by_a_full_payload() {
        let full = serde_json::to_string(&SubsystemsConfig::default())
            .expect("serialization of the default must succeed");
        let parsed: SubsystemsConfig =
            serde_json::from_str(&full).expect("deserialization of the full payload must succeed");
        let reencoded = serde_json::to_string(&parsed)
            .expect("re-serialization of the parsed value must succeed");
        assert_eq!(full, reencoded);

        // The top-level struct itself is a struct with fields, so it
        // needs the same coverage. Deserialize a payload that omits
        // every subsystem at the top level and confirm the result
        // matches the default at the JSON level.
        let empty_top: SubsystemsConfig =
            serde_json::from_str("{}").expect("empty top-level JSON must deserialize");
        assert_eq!(
            serde_json::to_string(&empty_top).unwrap(),
            full,
            "deserializing {{}} at the top level must produce the same value as Default"
        );
    }

    #[test]
    fn license_tier_configs_differ_in_the_expected_fields() {
        let free = LicenseSubsystemConfig::free_tier();
        let pro = LicenseSubsystemConfig::pro_tier();
        let enterprise = LicenseSubsystemConfig::enterprise_tier();

        assert!(free.daily_premium_limit < pro.daily_premium_limit);
        assert!(pro.daily_premium_limit < enterprise.daily_premium_limit);

        assert!(free.max_concurrent_instances < pro.max_concurrent_instances);
        assert!(pro.max_concurrent_instances < enterprise.max_concurrent_instances);

        assert!(free.degraded_max_iterations < pro.degraded_max_iterations);
        assert!(pro.degraded_max_iterations < enterprise.degraded_max_iterations);
    }

    #[test]
    fn free_tier_matches_the_default() {
        assert_eq!(
            LicenseSubsystemConfig::free_tier().daily_premium_limit,
            LicenseSubsystemConfig::default().daily_premium_limit,
        );
    }

    #[test]
    fn every_tier_config_passes_validation() {
        let config = SubsystemsConfig {
            license: LicenseSubsystemConfig::pro_tier(),
            ..Default::default()
        };
        assert!(config.validate().is_ok());

        let config = SubsystemsConfig {
            license: LicenseSubsystemConfig::enterprise_tier(),
            ..Default::default()
        };
        assert!(config.validate().is_ok());
    }
}
