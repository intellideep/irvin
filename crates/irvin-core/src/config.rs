//! Configuration for the ONNX inference engine.
//!
//! This module defines `InferenceConfig`, the structure that describes
//! where the ONNX models live, how the session state is stored, and
//! what the tuning parameters for the compression pipeline are. The
//! configuration is read once during engine startup and stays fixed for
//! the lifetime of the process.
//!
//! Instances are built through `InferenceConfigBuilder`, which provides
//! a fluent API and validates the configuration at the point where the
//! caller transitions from builder to config. Three terminal methods
//! are available. `build` performs the complete set of validations and
//! returns a `Result`. `build_with_values_validated` checks the URL
//! format, the workspace identifier, and the numeric ranges but skips
//! the file existence checks, which is what a test needs when it wants
//! to catch a typo in the configuration without placing model files on
//! disk. `build_unchecked` returns the configuration without any
//! validation and is intended for benchmarks and for callers that have
//! already established that the configuration is correct.
//!
//! The module also exposes two helpers for resolving the default model
//! location. `irvin_home_dir` returns the platform-specific `~/.irvin`
//! directory and `default_models_path` returns the `models`
//! subdirectory of that location. Both are used by the download step at
//! startup and by the default values in `InferenceConfig`.
use crate::error::{IrvinError, Result};
use std::path::PathBuf;
use std::time::Duration;
use url::Url;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Returns the platform-specific Irvin home directory.
///
/// On Linux and macOS the directory is `$HOME/.irvin`. On Windows it is
/// `%USERPROFILE%\.irvin`. When neither environment variable is set the
/// function falls back to `./.irvin`, which should never happen in
/// practice because every supported platform defines one of the two.
/// The naming convention mirrors other tooling that stores state under
/// a dot-directory in the user home, such as `.cargo` and `.config`.
#[must_use]
pub fn irvin_home_dir() -> PathBuf {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".irvin")
}

/// Returns the default directory for the ONNX models, which is the
/// `models` subdirectory of the Irvin home directory.
///
/// The models are shared across every project on the machine, so the
/// download step runs once and every workspace picks them up from the
/// same location. A per-project override is available through the
/// model path fields of `InferenceConfig`.
#[must_use]
pub fn default_models_path() -> PathBuf {
    irvin_home_dir().join("models")
}

/// Configuration for the ONNX inference engine.
///
/// Instances are built through `InferenceConfig::builder`, which
/// provides a fluent API and validates the configuration when `build`
/// is called. Every field has a default so a caller can override only
/// the values that differ from the shipped configuration and leave the
/// rest untouched.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InferenceConfig {
    /// Redis connection URL used by the storage backend.
    pub redis_url: String,
    /// Workspace identifier used for multi-tenant isolation. The value
    /// must be between one and sixty-four characters long and contain
    /// only alphanumeric characters, hyphens, and underscores.
    pub workspace_id: String,
    /// Path to the SSM encoder ONNX model.
    pub ssm_model_path: PathBuf,
    /// Path to the policy network ONNX model.
    pub policy_model_path: PathBuf,
    /// Path to the sentence embedding ONNX model.
    pub embedding_model_path: PathBuf,
    /// Path to the projector ONNX model that maps embeddings into the
    /// SSM input space.
    pub projector_model_path: PathBuf,
    /// Path to the integrity verifier ONNX model. The field is optional
    /// because the verifier is only needed when the caller wants the
    /// DeBERTa-based integrity score. When the field is `None` the
    /// pipeline falls back to a cosine similarity check on the
    /// embeddings.
    pub verifier_model_path: Option<PathBuf>,
    /// Path to the code repository that the graph subsystem indexes.
    pub repo_path: PathBuf,
    /// Maximum input sequence length accepted by the SSM encoder. The
    /// value must be greater than zero.
    pub max_seq_len: usize,
    /// Dimension of the sentence embedding vector. The typical value is
    /// three hundred eighty-four for the MiniLM family. The value must
    /// be greater than zero.
    pub embedding_dim: usize,
    /// Dimension of the projected vector that feeds the SSM encoder.
    /// The typical value is five hundred twelve. The value must be
    /// greater than zero.
    pub projected_dim: usize,
    /// Base survival threshold used by the policy network before the
    /// adaptive calibrator adjusts it. The value must lie in the closed
    /// interval between zero and one.
    pub base_tau: f32,
    /// Target error rate that the adaptive calibrator aims to maintain.
    /// The value must lie in the closed interval between zero and one.
    pub target_error_rate: f32,
    /// Number of recent outcomes the calibrator averages over when it
    /// computes its adjustment. The value must be greater than zero.
    pub calibration_window_size: usize,
    /// Whether to persist the SSM hidden state between calls so a
    /// session can resume across process restarts.
    pub enable_ssm_checkpointing: bool,
    /// Whether to enable the speculative max mode of the pipeline,
    /// which generates several candidate masks and picks the one with
    /// the highest integrity score.
    pub enable_speculative_max_mode: bool,
    /// Port on which the health and metrics server listens. The value
    /// must be greater than zero.
    pub health_port: u16,
    /// Interval between telemetry exports.
    pub telemetry_interval: Duration,
    /// Maximum number of telemetry events buffered before the oldest
    /// are dropped. The value must be greater than zero.
    pub telemetry_queue_size: usize,
    /// Debounce applied to file system events before the graph is
    /// re-indexed.
    pub watcher_debounce: Duration,
    /// Connection timeout for Redis operations.
    pub redis_timeout: Duration,
    /// Maximum number of retries for transient errors such as network
    /// timeouts and server errors.
    pub max_retries: u32,
    /// Base delay for the exponential retry backoff. The actual delay
    /// doubles on each attempt up to an internal cap.
    pub retry_base_delay: Duration,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        let models = default_models_path();
        Self {
            redis_url: "redis://localhost:6379".to_string(),
            workspace_id: "default".to_string(),
            ssm_model_path: models.join("ssm_encoder.onnx"),
            policy_model_path: models.join("policy_distilled.onnx"),
            embedding_model_path: models.join("all-MiniLM-L6-v2/model.onnx"),
            projector_model_path: models.join("proj_layer.onnx"),
            verifier_model_path: None,
            repo_path: PathBuf::from("."),
            max_seq_len: 512,
            embedding_dim: 384,
            projected_dim: 512,
            base_tau: 0.45,
            target_error_rate: 0.05,
            calibration_window_size: 50,
            enable_ssm_checkpointing: false,
            enable_speculative_max_mode: false,
            health_port: 8080,
            telemetry_interval: Duration::from_secs(5),
            telemetry_queue_size: 10000,
            watcher_debounce: Duration::from_millis(1500),
            redis_timeout: Duration::from_secs(5),
            max_retries: 3,
            retry_base_delay: Duration::from_secs(1),
        }
    }
}

impl InferenceConfig {
    /// Returns a builder that starts from the shipped defaults.
    #[must_use]
    pub fn builder() -> InferenceConfigBuilder {
        InferenceConfigBuilder::new()
    }

    /// Validates every invariant the runtime relies on.
    ///
    /// The checks run in a fixed order: the Redis URL is parsed, the
    /// workspace identifier is checked for length and for character
    /// set, the four required model files are checked for existence,
    /// the optional verifier model is checked when it is present, and
    /// finally the numeric parameters are checked against their
    /// individual ranges. The first failure is returned and later
    /// checks are not performed, which keeps the error message focused
    /// on a single actionable problem. Every error carries the name of
    /// the offending field so the caller can surface a precise message
    /// without inspecting the whole configuration.
    pub fn validate(&self) -> Result<()> {
        Url::parse(&self.redis_url).map_err(|e| {
            IrvinError::config_field(format!("Invalid Redis URL: {}", e), "redis_url")
        })?;

        if self.workspace_id.is_empty() {
            return Err(IrvinError::config_field(
                "Workspace ID cannot be empty",
                "workspace_id",
            ));
        }

        if self.workspace_id.len() > 64 {
            return Err(IrvinError::config_field(
                "Workspace ID must be 64 characters or less",
                "workspace_id",
            ));
        }

        if !self
            .workspace_id
            .chars()
            .all(|c| c.is_alphanumeric() || c == '-' || c == '_')
        {
            return Err(IrvinError::config_field(
                "Workspace ID must contain only alphanumeric characters, hyphens, or underscores",
                "workspace_id",
            ));
        }

        if !self.ssm_model_path.exists() {
            return Err(IrvinError::config_field(
                format!("SSM model not found: {:?}", self.ssm_model_path),
                "ssm_model_path",
            ));
        }

        if !self.policy_model_path.exists() {
            return Err(IrvinError::config_field(
                format!("Policy model not found: {:?}", self.policy_model_path),
                "policy_model_path",
            ));
        }

        if !self.embedding_model_path.exists() {
            return Err(IrvinError::config_field(
                format!("Embedding model not found: {:?}", self.embedding_model_path),
                "embedding_model_path",
            ));
        }

        if !self.projector_model_path.exists() {
            return Err(IrvinError::config_field(
                format!("Projector model not found: {:?}", self.projector_model_path),
                "projector_model_path",
            ));
        }

        if let Some(ref verifier_path) = self.verifier_model_path {
            if !verifier_path.exists() {
                return Err(IrvinError::config_field(
                    format!("Verifier model not found: {:?}", verifier_path),
                    "verifier_model_path",
                ));
            }
        }

        if self.max_seq_len == 0 {
            return Err(IrvinError::config_field(
                "max_seq_len must be greater than 0",
                "max_seq_len",
            ));
        }

        if self.embedding_dim == 0 {
            return Err(IrvinError::config_field(
                "embedding_dim must be greater than 0",
                "embedding_dim",
            ));
        }

        if self.projected_dim == 0 {
            return Err(IrvinError::config_field(
                "projected_dim must be greater than 0",
                "projected_dim",
            ));
        }

        if !(0.0..=1.0).contains(&self.base_tau) {
            return Err(IrvinError::config_field(
                "base_tau must be between 0.0 and 1.0",
                "base_tau",
            ));
        }

        if !(0.0..=1.0).contains(&self.target_error_rate) {
            return Err(IrvinError::config_field(
                "target_error_rate must be between 0.0 and 1.0",
                "target_error_rate",
            ));
        }

        if self.calibration_window_size == 0 {
            return Err(IrvinError::config_field(
                "calibration_window_size must be greater than 0",
                "calibration_window_size",
            ));
        }

        if self.health_port == 0 {
            return Err(IrvinError::config_field(
                "health_port must be greater than 0",
                "health_port",
            ));
        }

        if self.telemetry_queue_size == 0 {
            return Err(IrvinError::config_field(
                "telemetry_queue_size must be greater than 0",
                "telemetry_queue_size",
            ));
        }

        Ok(())
    }
}

/// Builder for `InferenceConfig`.
///
/// Every setter consumes the builder, mutates one field, and returns
/// the builder so calls chain. The two terminal methods are `build`,
/// which validates and returns a `Result`, and `build_unchecked`, which
/// returns the configuration without validation.
#[derive(Debug, Clone, Default)]
pub struct InferenceConfigBuilder {
    config: InferenceConfig,
}

impl InferenceConfigBuilder {
    /// Returns a builder that starts from the shipped defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: InferenceConfig::default(),
        }
    }

    /// Overrides the Redis connection URL.
    #[must_use]
    pub fn redis_url<S: Into<String>>(mut self, url: S) -> Self {
        self.config.redis_url = url.into();
        self
    }

    /// Overrides the workspace identifier.
    #[must_use]
    pub fn workspace_id<S: Into<String>>(mut self, id: S) -> Self {
        self.config.workspace_id = id.into();
        self
    }

    /// Overrides the path to the SSM encoder model.
    #[must_use]
    pub fn ssm_model_path<P: Into<PathBuf>>(mut self, path: P) -> Self {
        self.config.ssm_model_path = path.into();
        self
    }

    /// Overrides the path to the policy network model.
    #[must_use]
    pub fn policy_model_path<P: Into<PathBuf>>(mut self, path: P) -> Self {
        self.config.policy_model_path = path.into();
        self
    }

    /// Overrides the path to the sentence embedding model.
    #[must_use]
    pub fn embedding_model_path<P: Into<PathBuf>>(mut self, path: P) -> Self {
        self.config.embedding_model_path = path.into();
        self
    }

    /// Overrides the path to the projector model.
    #[must_use]
    pub fn projector_model_path<P: Into<PathBuf>>(mut self, path: P) -> Self {
        self.config.projector_model_path = path.into();
        self
    }

    /// Sets the optional path to the integrity verifier model.
    #[must_use]
    pub fn verifier_model_path<P: Into<PathBuf>>(mut self, path: P) -> Self {
        self.config.verifier_model_path = Some(path.into());
        self
    }

    /// Overrides the path to the repository that the graph indexes.
    #[must_use]
    pub fn repo_path<P: Into<PathBuf>>(mut self, path: P) -> Self {
        self.config.repo_path = path.into();
        self
    }

    /// Overrides the maximum sequence length.
    #[must_use]
    pub fn max_seq_len(mut self, len: usize) -> Self {
        self.config.max_seq_len = len;
        self
    }

    /// Overrides the embedding dimension.
    #[must_use]
    pub fn embedding_dim(mut self, dim: usize) -> Self {
        self.config.embedding_dim = dim;
        self
    }

    /// Overrides the projected dimension.
    #[must_use]
    pub fn projected_dim(mut self, dim: usize) -> Self {
        self.config.projected_dim = dim;
        self
    }

    /// Overrides the base tau threshold.
    #[must_use]
    pub fn base_tau(mut self, tau: f32) -> Self {
        self.config.base_tau = tau;
        self
    }

    /// Overrides the target error rate.
    #[must_use]
    pub fn target_error_rate(mut self, rate: f32) -> Self {
        self.config.target_error_rate = rate;
        self
    }

    /// Overrides the calibration window size.
    #[must_use]
    pub fn calibration_window_size(mut self, size: usize) -> Self {
        self.config.calibration_window_size = size;
        self
    }

    /// Enables or disables SSM state checkpointing.
    #[must_use]
    pub fn enable_ssm_checkpointing(mut self, enable: bool) -> Self {
        self.config.enable_ssm_checkpointing = enable;
        self
    }

    /// Enables or disables the speculative max mode.
    #[must_use]
    pub fn enable_speculative_max_mode(mut self, enable: bool) -> Self {
        self.config.enable_speculative_max_mode = enable;
        self
    }

    /// Overrides the health and metrics server port.
    #[must_use]
    pub fn health_port(mut self, port: u16) -> Self {
        self.config.health_port = port;
        self
    }

    /// Overrides the telemetry export interval.
    #[must_use]
    pub fn telemetry_interval(mut self, interval: Duration) -> Self {
        self.config.telemetry_interval = interval;
        self
    }

    /// Overrides the telemetry queue size.
    #[must_use]
    pub fn telemetry_queue_size(mut self, size: usize) -> Self {
        self.config.telemetry_queue_size = size;
        self
    }

    /// Overrides the file watcher debounce interval.
    #[must_use]
    pub fn watcher_debounce(mut self, debounce: Duration) -> Self {
        self.config.watcher_debounce = debounce;
        self
    }

    /// Overrides the Redis connection timeout.
    #[must_use]
    pub fn redis_timeout(mut self, timeout: Duration) -> Self {
        self.config.redis_timeout = timeout;
        self
    }

    /// Overrides the maximum number of retries for transient errors.
    #[must_use]
    pub fn max_retries(mut self, retries: u32) -> Self {
        self.config.max_retries = retries;
        self
    }

    /// Overrides the base delay for the exponential retry backoff.
    #[must_use]
    pub fn retry_base_delay(mut self, delay: Duration) -> Self {
        self.config.retry_base_delay = delay;
        self
    }

    /// Validates and returns the accumulated configuration. The error
    /// carries the name of the field that failed validation.
    pub fn build(self) -> Result<InferenceConfig> {
        self.config.validate()?;
        Ok(self.config)
    }

    /// Returns the accumulated configuration without validation.
    ///
    /// The method performs no checks at all. It skips both the file
    /// existence checks and the URL format and range checks that
    /// `build` performs. Use it in tests, benchmarks, and any other
    /// context where the caller has already established that the
    /// configuration is correct or where the model files do not need
    /// to exist yet. The method cannot fail.
    #[must_use]
    pub fn build_unchecked(self) -> InferenceConfig {
        self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// Creates a temporary directory with placeholder files for the
    /// four required models and returns a builder whose model paths
    /// point at them. Tests that exercise validations other than the
    /// file existence checks use this helper so the file checks pass
    /// and the validation under test is the one that fires. Without
    /// it, a test that sets `base_tau = 2.0` would fail on
    /// `ssm_model_path` on a machine that does not have the models
    /// downloaded.
    fn builder_with_models(tmp: &TempDir) -> InferenceConfigBuilder {
        let ssm = tmp.path().join("ssm.onnx");
        let policy = tmp.path().join("policy.onnx");
        let embedding = tmp.path().join("embedding.onnx");
        let projector = tmp.path().join("projector.onnx");
        for path in [&ssm, &policy, &embedding, &projector] {
            std::fs::write(path, b"placeholder").expect("placeholder write");
        }
        InferenceConfig::builder()
            .ssm_model_path(ssm)
            .policy_model_path(policy)
            .embedding_model_path(embedding)
            .projector_model_path(projector)
    }

    #[test]
    fn irvin_home_dir_ends_with_the_dot_irvin_component() {
        let home = irvin_home_dir();
        assert_eq!(home.file_name().and_then(|n| n.to_str()), Some(".irvin"));
    }

    #[test]
    fn default_models_path_is_the_models_subdirectory_of_home() {
        assert_eq!(default_models_path(), irvin_home_dir().join("models"));
    }

    #[test]
    fn default_config_matches_the_documented_values() {
        let config = InferenceConfig::default();
        assert_eq!(config.redis_url, "redis://localhost:6379");
        assert_eq!(config.workspace_id, "default");
        assert_eq!(config.max_seq_len, 512);
        assert_eq!(config.embedding_dim, 384);
        assert_eq!(config.projected_dim, 512);
        assert_eq!(config.base_tau, 0.45);
        assert_eq!(config.target_error_rate, 0.05);
        assert_eq!(config.calibration_window_size, 50);
        assert!(!config.enable_ssm_checkpointing);
        assert!(!config.enable_speculative_max_mode);
        assert_eq!(config.health_port, 8080);
        assert_eq!(config.telemetry_interval, Duration::from_secs(5));
        assert_eq!(config.telemetry_queue_size, 10_000);
        assert_eq!(config.watcher_debounce, Duration::from_millis(1500));
        assert_eq!(config.redis_timeout, Duration::from_secs(5));
        assert_eq!(config.max_retries, 3);
        assert_eq!(config.retry_base_delay, Duration::from_secs(1));
        assert!(config.verifier_model_path.is_none());
        assert_eq!(config.repo_path, PathBuf::from("."));
    }

    #[test]
    fn builder_default_is_equivalent_to_new() {
        let from_default = InferenceConfigBuilder::default().build_unchecked();
        let from_new = InferenceConfigBuilder::new().build_unchecked();
        assert_eq!(from_default.redis_url, from_new.redis_url);
        assert_eq!(from_default.workspace_id, from_new.workspace_id);
        assert_eq!(from_default.max_seq_len, from_new.max_seq_len);
    }

    #[test]
    fn builder_overrides_every_field_it_exposes() {
        let config = InferenceConfig::builder()
            .redis_url("redis://custom:6380")
            .workspace_id("custom_ws")
            .max_seq_len(256)
            .embedding_dim(768)
            .projected_dim(1024)
            .base_tau(0.6)
            .target_error_rate(0.1)
            .calibration_window_size(100)
            .enable_ssm_checkpointing(true)
            .enable_speculative_max_mode(true)
            .health_port(9090)
            .telemetry_interval(Duration::from_secs(10))
            .telemetry_queue_size(5000)
            .watcher_debounce(Duration::from_millis(2000))
            .redis_timeout(Duration::from_secs(10))
            .max_retries(5)
            .retry_base_delay(Duration::from_secs(2))
            .build_unchecked();

        assert_eq!(config.redis_url, "redis://custom:6380");
        assert_eq!(config.workspace_id, "custom_ws");
        assert_eq!(config.max_seq_len, 256);
        assert_eq!(config.embedding_dim, 768);
        assert_eq!(config.projected_dim, 1024);
        assert_eq!(config.base_tau, 0.6);
        assert_eq!(config.target_error_rate, 0.1);
        assert_eq!(config.calibration_window_size, 100);
        assert!(config.enable_ssm_checkpointing);
        assert!(config.enable_speculative_max_mode);
        assert_eq!(config.health_port, 9090);
        assert_eq!(config.telemetry_interval, Duration::from_secs(10));
        assert_eq!(config.telemetry_queue_size, 5000);
        assert_eq!(config.watcher_debounce, Duration::from_millis(2000));
        assert_eq!(config.redis_timeout, Duration::from_secs(10));
        assert_eq!(config.max_retries, 5);
        assert_eq!(config.retry_base_delay, Duration::from_secs(2));
    }

    #[test]
    fn invalid_redis_url_is_rejected_with_the_redis_url_field() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .redis_url("not a url at all")
            .build()
            .expect_err("an unparsable URL must be rejected");
        assert_eq!(err.field(), Some("redis_url"));
        assert_eq!(err.category(), "config");
    }

    #[test]
    fn empty_workspace_id_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .workspace_id("")
            .build()
            .expect_err("an empty workspace identifier must be rejected");
        assert_eq!(err.field(), Some("workspace_id"));
    }

    #[test]
    fn workspace_id_at_the_sixty_four_character_boundary_is_accepted() {
        let tmp = TempDir::new().unwrap();
        let id = "a".repeat(64);
        builder_with_models(&tmp)
            .workspace_id(id)
            .build()
            .expect("sixty-four characters is the documented maximum");
    }

    #[test]
    fn workspace_id_above_the_sixty_four_character_boundary_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let id = "a".repeat(65);
        let err = builder_with_models(&tmp)
            .workspace_id(id)
            .build()
            .expect_err("sixty-five characters exceeds the documented maximum");
        assert_eq!(err.field(), Some("workspace_id"));
    }

    #[test]
    fn workspace_id_with_hyphens_and_underscores_is_accepted() {
        let tmp = TempDir::new().unwrap();
        builder_with_models(&tmp)
            .workspace_id("valid-workspace_123")
            .build()
            .expect("hyphens and underscores are documented as allowed");
    }

    #[test]
    fn workspace_id_with_a_space_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .workspace_id("invalid workspace")
            .build()
            .expect_err("a space is not in the allowed character set");
        assert_eq!(err.field(), Some("workspace_id"));
    }

    #[test]
    fn workspace_id_with_a_dot_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .workspace_id("tenant.a")
            .build()
            .expect_err("a dot is not in the allowed character set");
        assert_eq!(err.field(), Some("workspace_id"));
    }

    #[test]
    fn workspace_id_with_a_slash_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .workspace_id("tenant/a")
            .build()
            .expect_err("a slash is not in the allowed character set");
        assert_eq!(err.field(), Some("workspace_id"));
    }

    #[test]
    fn missing_ssm_model_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = InferenceConfig::builder()
            .ssm_model_path(tmp.path().join("missing.onnx"))
            .build()
            .expect_err("a missing SSM model must be rejected");
        assert_eq!(err.field(), Some("ssm_model_path"));
    }

    #[test]
    fn missing_policy_model_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let ssm = tmp.path().join("ssm.onnx");
        std::fs::write(&ssm, b"x").unwrap();
        let err = InferenceConfig::builder()
            .ssm_model_path(ssm)
            .policy_model_path(tmp.path().join("missing.onnx"))
            .build()
            .expect_err("a missing policy model must be rejected");
        assert_eq!(err.field(), Some("policy_model_path"));
    }

    #[test]
    fn missing_embedding_model_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let ssm = tmp.path().join("ssm.onnx");
        let policy = tmp.path().join("policy.onnx");
        std::fs::write(&ssm, b"x").unwrap();
        std::fs::write(&policy, b"x").unwrap();
        let err = InferenceConfig::builder()
            .ssm_model_path(ssm)
            .policy_model_path(policy)
            .embedding_model_path(tmp.path().join("missing.onnx"))
            .build()
            .expect_err("a missing embedding model must be rejected");
        assert_eq!(err.field(), Some("embedding_model_path"));
    }

    #[test]
    fn missing_projector_model_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let ssm = tmp.path().join("ssm.onnx");
        let policy = tmp.path().join("policy.onnx");
        let embedding = tmp.path().join("embedding.onnx");
        std::fs::write(&ssm, b"x").unwrap();
        std::fs::write(&policy, b"x").unwrap();
        std::fs::write(&embedding, b"x").unwrap();
        let err = InferenceConfig::builder()
            .ssm_model_path(ssm)
            .policy_model_path(policy)
            .embedding_model_path(embedding)
            .projector_model_path(tmp.path().join("missing.onnx"))
            .build()
            .expect_err("a missing projector model must be rejected");
        assert_eq!(err.field(), Some("projector_model_path"));
    }

    #[test]
    fn missing_verifier_model_is_rejected_when_the_path_is_set() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .verifier_model_path(tmp.path().join("missing_verifier.onnx"))
            .build()
            .expect_err("a verifier path that does not exist must be rejected");
        assert_eq!(err.field(), Some("verifier_model_path"));
    }

    #[test]
    fn absent_verifier_model_is_accepted() {
        let tmp = TempDir::new().unwrap();
        builder_with_models(&tmp)
            .build()
            .expect("a configuration with no verifier path must validate");
    }

    #[test]
    fn existing_models_pass_validation() {
        let tmp = TempDir::new().unwrap();
        let config = builder_with_models(&tmp)
            .build()
            .expect("a configuration with all files present must validate");
        assert_eq!(config.workspace_id, "default");
    }

    #[test]
    fn zero_max_seq_len_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .max_seq_len(0)
            .build()
            .expect_err("zero is not a valid sequence length");
        assert_eq!(err.field(), Some("max_seq_len"));
    }

    #[test]
    fn zero_embedding_dim_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .embedding_dim(0)
            .build()
            .expect_err("zero is not a valid embedding dimension");
        assert_eq!(err.field(), Some("embedding_dim"));
    }

    #[test]
    fn zero_projected_dim_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .projected_dim(0)
            .build()
            .expect_err("zero is not a valid projected dimension");
        assert_eq!(err.field(), Some("projected_dim"));
    }

    #[test]
    fn base_tau_at_each_boundary_of_the_closed_interval_is_accepted() {
        let tmp = TempDir::new().unwrap();
        for tau in [0.0_f32, 0.5, 1.0] {
            builder_with_models(&tmp)
                .base_tau(tau)
                .build()
                .unwrap_or_else(|_| panic!("base_tau {tau} should have been accepted"));
        }
    }

    #[test]
    fn base_tau_above_one_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .base_tau(1.001)
            .build()
            .expect_err("base_tau above one must be rejected");
        assert_eq!(err.field(), Some("base_tau"));
    }

    #[test]
    fn base_tau_negative_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .base_tau(-0.001)
            .build()
            .expect_err("a negative base_tau must be rejected");
        assert_eq!(err.field(), Some("base_tau"));
    }

    #[test]
    fn target_error_rate_at_each_boundary_is_accepted() {
        let tmp = TempDir::new().unwrap();
        for rate in [0.0_f32, 0.5, 1.0] {
            builder_with_models(&tmp)
                .target_error_rate(rate)
                .build()
                .unwrap_or_else(|_| panic!("target_error_rate {rate} should have been accepted"));
        }
    }

    #[test]
    fn target_error_rate_above_one_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .target_error_rate(1.001)
            .build()
            .expect_err("target_error_rate above one must be rejected");
        assert_eq!(err.field(), Some("target_error_rate"));
    }

    #[test]
    fn target_error_rate_negative_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .target_error_rate(-0.001)
            .build()
            .expect_err("a negative target_error_rate must be rejected");
        assert_eq!(err.field(), Some("target_error_rate"));
    }

    #[test]
    fn zero_calibration_window_size_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .calibration_window_size(0)
            .build()
            .expect_err("zero is not a valid window size");
        assert_eq!(err.field(), Some("calibration_window_size"));
    }

    #[test]
    fn zero_health_port_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .health_port(0)
            .build()
            .expect_err("zero is not a valid port");
        assert_eq!(err.field(), Some("health_port"));
    }

    #[test]
    fn zero_telemetry_queue_size_is_rejected() {
        let tmp = TempDir::new().unwrap();
        let err = builder_with_models(&tmp)
            .telemetry_queue_size(0)
            .build()
            .expect_err("zero is not a valid queue size");
        assert_eq!(err.field(), Some("telemetry_queue_size"));
    }

    #[test]
    fn build_unchecked_skips_the_file_existence_checks() {
        let config = InferenceConfig::builder()
            .ssm_model_path(PathBuf::from("/nonexistent/ssm.onnx"))
            .build_unchecked();
        assert_eq!(config.ssm_model_path, PathBuf::from("/nonexistent/ssm.onnx"));
    }

    #[test]
    fn build_unchecked_skips_the_url_format_check() {
        let config = InferenceConfig::builder()
            .redis_url("not a url at all")
            .build_unchecked();
        assert_eq!(config.redis_url, "not a url at all");
    }

    #[test]
    fn build_unchecked_skips_the_numeric_range_checks() {
        let config = InferenceConfig::builder()
            .max_seq_len(0)
            .base_tau(5.0)
            .build_unchecked();
        assert_eq!(config.max_seq_len, 0);
        assert_eq!(config.base_tau, 5.0);
    }

    #[test]
    fn clone_produces_an_independent_copy() {
        let original = InferenceConfig::builder()
            .workspace_id("original")
            .build_unchecked();
        let mut cloned = original.clone();
        cloned.workspace_id = "cloned".to_string();
        cloned.max_seq_len = 1;

        assert_eq!(original.workspace_id, "original");
        assert_eq!(original.max_seq_len, 512);
        assert_eq!(cloned.workspace_id, "cloned");
        assert_eq!(cloned.max_seq_len, 1);
    }

    #[test]
    fn debug_renders_the_type_name_and_a_field() {
        let rendered = format!("{:?}", InferenceConfig::default());
        assert!(rendered.contains("InferenceConfig"));
        assert!(rendered.contains("workspace_id"));
    }

    #[test]
    fn config_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<InferenceConfig>();
        assert_send_sync::<InferenceConfigBuilder>();
    }
}
