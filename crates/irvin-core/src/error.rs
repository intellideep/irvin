//! The error type used throughout the Irvin workspace.
//!
//! `IrvinError` is the single error type that every crate in the
//! workspace returns through its public API. The variants are grouped by
//! subsystem so a caller can branch on the category of failure without
//! matching a hierarchy of types. Each variant carries a human-readable
//! message and a small set of optional context fields that identify the
//! file, line, HTTP status, URL, or field name that produced the error.
//!
//! Three properties make the type suitable for the boundary between the
//! engine and its callers. The type is serializable when the `serde`
//! feature is enabled, so an error can be sent over the wire from a
//! remote worker back to the coordinator without losing its shape. The
//! type is comparable, which lets tests assert on the exact error that a
//! function returns rather than on the fact that it returned an error.
//! The type is a plain enum with no boxed trait object, so constructing
//! one is a direct allocation of the message string and nothing else.
//! The message and the contextual fields are the only allocations the
//! type performs.
//!
//! Every variant exposes a constructor. The plain constructors take just
//! a message. The suffixed constructors `_with_source`, `_with_status`,
//! `_with_url`, and `_with_location` add the corresponding contextual
//! field. A caller that wants to attach an upstream error should use the
//! `_with_source` variants, which stringify the source into a
//! `source_description` field. The field is skipped during
//! serialization because the upstream error is not serializable in
//! general and because the error is expected to cross the wire as data,
//! not as a chain.

use std::path::PathBuf;

/// Result alias that defaults the error type to `IrvinError`.
pub type Result<T, E = IrvinError> = std::result::Result<T, E>;

/// Enterprise-grade error type for the Irvin workspace.
///
/// The variants partition the failure modes into the subsystems that
/// produce them. `ModelLoad` covers the startup path where a required
/// ONNX artifact is missing or cannot be read. `Inference` covers the
/// runtime path where a model is present but a session fails.
/// `Storage` covers Redis, SQLite, and file system failures. `Parse`
/// covers the tree-sitter and diff parsers. `Config` covers the
/// configuration loaders and validation. `Network` covers every
/// outbound HTTP call, including the LLM providers and the licensing
/// backends. `Validation` covers input validation that is distinct
/// from configuration validation. `RateLimitExceeded` covers the
/// freemium and trial quota checks. `Internal` covers invariant
/// violations that should never reach a user but that still need a
/// carrier.
///
/// The `source_description` field on the variants that carry it is
/// excluded from equality. Two errors that differ only in the upstream
/// error they were built from are considered equal, because the
/// description is diagnostic context rather than part of the error's
/// identity.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IrvinError {
    /// A model failed to load or initialize.
    ModelLoad {
        /// Human-readable description of the failure.
        message: String,
        /// Stringified form of the upstream error, when one exists.
        /// The field is skipped during serialization because the
        /// upstream error is not serializable in general.
        #[cfg_attr(feature = "serde", serde(skip))]
        source_description: Option<String>,
    },
    /// A model failed during inference.
    Inference {
        /// Human-readable description of the failure.
        message: String,
        /// Stringified form of the upstream error, when one exists.
        #[cfg_attr(feature = "serde", serde(skip))]
        source_description: Option<String>,
    },
    /// A storage operation failed.
    Storage {
        /// Human-readable description of the failure.
        message: String,
        /// Stringified form of the upstream error, when one exists.
        #[cfg_attr(feature = "serde", serde(skip))]
        source_description: Option<String>,
    },
    /// A parser failed on a file.
    Parse {
        /// Human-readable description of the failure.
        message: String,
        /// Path of the file that failed to parse, when known.
        file_path: Option<PathBuf>,
        /// One-indexed line number where the failure was detected.
        line: Option<usize>,
        /// One-indexed column number where the failure was detected.
        column: Option<usize>,
    },
    /// A configuration value failed validation.
    Config {
        /// Human-readable description of the failure.
        message: String,
        /// Name of the field that failed, when the failure is
        /// attributable to a single field.
        field: Option<String>,
    },
    /// An outbound network request failed.
    Network {
        /// Human-readable description of the failure.
        message: String,
        /// HTTP status code returned by the remote, when one was
        /// received.
        status_code: Option<u16>,
        /// URL of the request that failed, when known.
        url: Option<String>,
    },
    /// An input value failed validation.
    Validation {
        /// Human-readable description of the failure.
        message: String,
        /// Name of the field that failed, when the failure is
        /// attributable to a single field.
        field: Option<String>,
    },
    /// A per-user quota was exhausted.
    RateLimitExceeded {
        /// Human-readable description of the failure.
        message: String,
        /// Number of requests still available. The value is zero when
        /// the quota is exactly exhausted.
        remaining: u32,
    },
    /// An invariant was violated. The variant should never surface to
    /// a user; it exists so a caller can propagate a failure without
    /// inventing a message.
    Internal {
        /// Human-readable description of the failure.
        message: String,
        /// Stringified form of the upstream error, when one exists.
        #[cfg_attr(feature = "serde", serde(skip))]
        source_description: Option<String>,
    },
}

impl IrvinError {
    /// Creates a model load error without an upstream source.
    #[must_use]
    pub fn model_load<S: Into<String>>(message: S) -> Self {
        Self::ModelLoad {
            message: message.into(),
            source_description: None,
        }
    }

    /// Creates a model load error and stringifies the upstream source
    /// into the `source_description` field.
    #[must_use]
    pub fn model_load_with_source<S, E>(message: S, source: E) -> Self
    where
        S: Into<String>,
        E: std::error::Error,
    {
        Self::ModelLoad {
            message: message.into(),
            source_description: Some(source.to_string()),
        }
    }

    /// Creates an inference error without an upstream source.
    #[must_use]
    pub fn inference<S: Into<String>>(message: S) -> Self {
        Self::Inference {
            message: message.into(),
            source_description: None,
        }
    }

    /// Creates an inference error and stringifies the upstream source
    /// into the `source_description` field.
    #[must_use]
    pub fn inference_with_source<S, E>(message: S, source: E) -> Self
    where
        S: Into<String>,
        E: std::error::Error,
    {
        Self::Inference {
            message: message.into(),
            source_description: Some(source.to_string()),
        }
    }

    /// Creates a storage error without an upstream source.
    #[must_use]
    pub fn storage<S: Into<String>>(message: S) -> Self {
        Self::Storage {
            message: message.into(),
            source_description: None,
        }
    }

    /// Creates a storage error and stringifies the upstream source into
    /// the `source_description` field. The bound on the source is
    /// `Display` rather than `Error` because storage failures are often
    /// reported by `std::fmt::Display` implementors such as
    /// `anyhow::Error` that do not implement `std::error::Error`
    /// directly.
    #[must_use]
    pub fn storage_with_source<S, E>(message: S, source: E) -> Self
    where
        S: Into<String>,
        E: std::fmt::Display,
    {
        Self::Storage {
            message: message.into(),
            source_description: Some(source.to_string()),
        }
    }

    /// Creates a parse error without a location.
    #[must_use]
    pub fn parse<S: Into<String>>(message: S) -> Self {
        Self::Parse {
            message: message.into(),
            file_path: None,
            line: None,
            column: None,
        }
    }

    /// Creates a parse error with a file path, a line, and a column.
    /// The line and column are one-indexed to match the convention used
    /// by most compilers and editors.
    #[must_use]
    pub fn parse_with_location<S, P>(message: S, file_path: P, line: usize, column: usize) -> Self
    where
        S: Into<String>,
        P: Into<PathBuf>,
    {
        Self::Parse {
            message: message.into(),
            file_path: Some(file_path.into()),
            line: Some(line),
            column: Some(column),
        }
    }

    /// Creates a configuration error without a field name.
    #[must_use]
    pub fn config<S: Into<String>>(message: S) -> Self {
        Self::Config {
            message: message.into(),
            field: None,
        }
    }

    /// Creates a configuration error attributed to a specific field.
    #[must_use]
    pub fn config_field<S1, S2>(message: S1, field: S2) -> Self
    where
        S1: Into<String>,
        S2: Into<String>,
    {
        Self::Config {
            message: message.into(),
            field: Some(field.into()),
        }
    }

    /// Creates a configuration error that represents a licensing
    /// failure. The function prefixes the message with `License error:`
    /// and sets the field to `license` so a caller can distinguish a
    /// licensing failure from a general configuration failure without a
    /// dedicated variant.
    #[must_use]
    pub fn license_error<S: Into<String>>(message: S) -> Self {
        Self::Config {
            message: format!("License error: {}", message.into()),
            field: Some("license".to_string()),
        }
    }

    /// Creates a network error without a status code or a URL.
    #[must_use]
    pub fn network<S: Into<String>>(message: S) -> Self {
        Self::Network {
            message: message.into(),
            status_code: None,
            url: None,
        }
    }

    /// Creates a network error attributed to an HTTP status code.
    #[must_use]
    pub fn network_with_status<S: Into<String>>(message: S, status_code: u16) -> Self {
        Self::Network {
            message: message.into(),
            status_code: Some(status_code),
            url: None,
        }
    }

    /// Creates a network error attributed to a URL.
    #[must_use]
    pub fn network_with_url<S1, S2>(message: S1, url: S2) -> Self
    where
        S1: Into<String>,
        S2: Into<String>,
    {
        Self::Network {
            message: message.into(),
            status_code: None,
            url: Some(url.into()),
        }
    }

    /// Creates a validation error without a field name.
    #[must_use]
    pub fn validation<S: Into<String>>(message: S) -> Self {
        Self::Validation {
            message: message.into(),
            field: None,
        }
    }

    /// Creates a validation error attributed to a specific field.
    #[must_use]
    pub fn validation_field<S1, S2>(message: S1, field: S2) -> Self
    where
        S1: Into<String>,
        S2: Into<String>,
    {
        Self::Validation {
            message: message.into(),
            field: Some(field.into()),
        }
    }

    /// Creates a rate limit error. The function is used by the freemium
    /// and trial quota checks. The `remaining` parameter is the number
    /// of requests still available and is expected to be zero when the
    /// quota is exactly exhausted.
    #[must_use]
    pub fn rate_limit_exceeded<S: Into<String>>(message: S, remaining: u32) -> Self {
        Self::RateLimitExceeded {
            message: message.into(),
            remaining,
        }
    }

    /// Creates an internal error without an upstream source.
    #[must_use]
    pub fn internal<S: Into<String>>(message: S) -> Self {
        Self::Internal {
            message: message.into(),
            source_description: None,
        }
    }

    /// Creates an internal error and stringifies the upstream source
    /// into the `source_description` field.
    #[must_use]
    pub fn internal_with_source<S, E>(message: S, source: E) -> Self
    where
        S: Into<String>,
        E: std::error::Error,
    {
        Self::Internal {
            message: message.into(),
            source_description: Some(source.to_string()),
        }
    }

    /// Returns the human-readable message regardless of the variant.
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::ModelLoad { message, .. }
            | Self::Inference { message, .. }
            | Self::Storage { message, .. }
            | Self::Parse { message, .. }
            | Self::Config { message, .. }
            | Self::Network { message, .. }
            | Self::Validation { message, .. }
            | Self::RateLimitExceeded { message, .. }
            | Self::Internal { message, .. } => message,
        }
    }

    /// Reports whether the error is retryable at the call site.
    ///
    /// The variants that return true are `Network`, `Storage`, and
    /// `Inference`, because each of them can be caused by a transient
    /// condition that resolves on its own. Every other variant returns
    /// false. `RateLimitExceeded` returns false because retrying
    /// immediately cannot succeed; the caller must wait for the window
    /// to reset or upgrade the account.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::Network { .. } | Self::Storage { .. } | Self::Inference { .. }
        )
    }

    /// Returns the static category name that identifies the variant.
    /// The value is intended for metrics labels and log fields and is
    /// stable across releases.
    #[must_use]
    pub fn category(&self) -> &'static str {
        match self {
            Self::ModelLoad { .. } => "model_load",
            Self::Inference { .. } => "inference",
            Self::Storage { .. } => "storage",
            Self::Parse { .. } => "parse",
            Self::Config { .. } => "config",
            Self::Network { .. } => "network",
            Self::Validation { .. } => "validation",
            Self::RateLimitExceeded { .. } => "rate_limit",
            Self::Internal { .. } => "internal",
        }
    }

    /// Returns the HTTP status code when the error is a network error
    /// that carried one.
    #[must_use]
    pub fn status_code(&self) -> Option<u16> {
        match self {
            Self::Network { status_code, .. } => *status_code,
            _ => None,
        }
    }

    /// Returns the field name when the error is a configuration or
    /// validation error that was attributed to a single field.
    #[must_use]
    pub fn field(&self) -> Option<&str> {
        match self {
            Self::Config { field, .. } | Self::Validation { field, .. } => {
                field.as_ref().map(String::as_str)
            }
            _ => None,
        }
    }

    /// Returns the remaining request count when the error is a rate
    /// limit error.
    #[must_use]
    pub fn remaining_requests(&self) -> Option<u32> {
        match self {
            Self::RateLimitExceeded { remaining, .. } => Some(*remaining),
            _ => None,
        }
    }
}

impl PartialEq for IrvinError {
    /// Compares two errors for equality.
    ///
    /// The comparison first checks that the two values are the same
    /// variant and then compares the fields that define the variant's
    /// identity. The `source_description` field is deliberately excluded
    /// from the comparison, so two errors that were built from different
    /// upstream sources but carry the same message and the same
    /// contextual fields are considered equal. The exclusion lets tests
    /// assert on the shape of an error without having to construct the
    /// same upstream source that the production code saw.
    fn eq(&self, other: &Self) -> bool {
        if std::mem::discriminant(self) != std::mem::discriminant(other) {
            return false;
        }
        match (self, other) {
            (Self::ModelLoad { message: m1, .. }, Self::ModelLoad { message: m2, .. })
            | (Self::Inference { message: m1, .. }, Self::Inference { message: m2, .. })
            | (Self::Storage { message: m1, .. }, Self::Storage { message: m2, .. })
            | (Self::Internal { message: m1, .. }, Self::Internal { message: m2, .. }) => {
                m1 == m2
            }
            (
                Self::Parse {
                    message: m1,
                    file_path: p1,
                    line: l1,
                    column: c1,
                },
                Self::Parse {
                    message: m2,
                    file_path: p2,
                    line: l2,
                    column: c2,
                },
            ) => m1 == m2 && p1 == p2 && l1 == l2 && c1 == c2,
            (
                Self::Config {
                    message: m1,
                    field: f1,
                },
                Self::Config {
                    message: m2,
                    field: f2,
                },
            )
            | (
                Self::Validation {
                    message: m1,
                    field: f1,
                },
                Self::Validation {
                    message: m2,
                    field: f2,
                },
            ) => m1 == m2 && f1 == f2,
            (
                Self::Network {
                    message: m1,
                    status_code: s1,
                    url: u1,
                },
                Self::Network {
                    message: m2,
                    status_code: s2,
                    url: u2,
                },
            ) => m1 == m2 && s1 == s2 && u1 == u2,
            (
                Self::RateLimitExceeded {
                    message: m1,
                    remaining: r1,
                },
                Self::RateLimitExceeded {
                    message: m2,
                    remaining: r2,
                },
            ) => m1 == m2 && r1 == r2,
            _ => false,
        }
    }
}

impl Eq for IrvinError {}

impl std::fmt::Display for IrvinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModelLoad { message, .. } => write!(f, "Model load error: {}", message),
            Self::Inference { message, .. } => write!(f, "Inference error: {}", message),
            Self::Storage { message, .. } => write!(f, "Storage error: {}", message),
            Self::Parse {
                message,
                file_path,
                line,
                column,
            } => {
                write!(f, "Parse error: {}", message)?;
                if let Some(path) = file_path {
                    write!(f, " in {}", path.display())?;
                }
                if let Some(line) = line {
                    write!(f, " at line {}", line)?;
                    if let Some(col) = column {
                        write!(f, ", column {}", col)?;
                    }
                }
                Ok(())
            }
            Self::Config { message, field } => {
                write!(f, "Configuration error: {}", message)?;
                if let Some(field) = field {
                    write!(f, " (field: {})", field)?;
                }
                Ok(())
            }
            Self::Network {
                message,
                status_code,
                url,
            } => {
                write!(f, "Network error: {}", message)?;
                if let Some(status) = status_code {
                    write!(f, " (HTTP {})", status)?;
                }
                if let Some(url) = url {
                    write!(f, " for {}", url)?;
                }
                Ok(())
            }
            Self::Validation { message, field } => {
                write!(f, "Validation error: {}", message)?;
                if let Some(field) = field {
                    write!(f, " (field: {})", field)?;
                }
                Ok(())
            }
            Self::RateLimitExceeded { message, remaining } => {
                write!(
                    f,
                    "Rate limit exceeded: {} (remaining: {})",
                    message, remaining
                )
            }
            Self::Internal { message, .. } => write!(f, "Internal error: {}", message),
        }
    }
}

impl std::error::Error for IrvinError {
    /// Returns `None` for every variant.
    ///
    /// The upstream error is captured at construction time and
    /// stringified into the `source_description` field, which is not
    /// accessible through the `source` method because the field is a
    /// `String` and the trait requires a reference to a
    /// `std::error::Error`. Preserving the original error would require
    /// a boxed trait object in the enum, which would break the
    /// serialization contract and add an allocation to every error. The
    /// stringified form is available through the `Display`
    /// implementation when it is present, and the field itself is
    /// public so a caller can read it directly.
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

impl From<std::io::Error> for IrvinError {
    fn from(err: std::io::Error) -> Self {
        Self::storage_with_source("I/O error", err)
    }
}

impl From<url::ParseError> for IrvinError {
    fn from(err: url::ParseError) -> Self {
        Self::config_field(format!("Invalid URL: {}", err), "url")
    }
}

#[cfg(feature = "serde")]
impl From<serde_json::Error> for IrvinError {
    fn from(err: serde_json::Error) -> Self {
        Self::internal_with_source("JSON serialization error", err)
    }
}

impl From<uuid::Error> for IrvinError {
    fn from(err: uuid::Error) -> Self {
        Self::internal_with_source("UUID generation error", err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_model_load_includes_the_prefix_and_the_message() {
        let err = IrvinError::model_load("test error");
        assert_eq!(err.to_string(), "Model load error: test error");
    }

    #[test]
    fn display_inference_includes_the_prefix_and_the_message() {
        let err = IrvinError::inference("session failed");
        assert_eq!(err.to_string(), "Inference error: session failed");
    }

    #[test]
    fn display_storage_includes_the_prefix_and_the_message() {
        let err = IrvinError::storage("redis down");
        assert_eq!(err.to_string(), "Storage error: redis down");
    }

    #[test]
    fn display_parse_includes_the_location_when_both_fields_are_present() {
        let err = IrvinError::parse_with_location("syntax error", "test.py", 10, 5);
        assert_eq!(
            err.to_string(),
            "Parse error: syntax error in test.py at line 10, column 5"
        );
    }

    #[test]
    fn display_parse_without_a_location_omits_the_suffix() {
        let err = IrvinError::parse("unexpected token");
        assert_eq!(err.to_string(), "Parse error: unexpected token");
    }

    #[test]
    fn display_parse_with_a_file_path_but_no_line_omits_the_line_suffix() {
        let err = IrvinError::Parse {
            message: "bad input".to_string(),
            file_path: Some(PathBuf::from("a.rs")),
            line: None,
            column: None,
        };
        assert_eq!(err.to_string(), "Parse error: bad input in a.rs");
    }

    #[test]
    fn display_config_without_a_field_omits_the_parenthesis() {
        let err = IrvinError::config("something is wrong");
        assert_eq!(err.to_string(), "Configuration error: something is wrong");
    }

    #[test]
    fn display_config_with_a_field_appends_the_field_in_parentheses() {
        let err = IrvinError::config_field("invalid value", "timeout");
        assert_eq!(
            err.to_string(),
            "Configuration error: invalid value (field: timeout)"
        );
    }

    #[test]
    fn display_network_without_context_omits_the_suffix() {
        let err = IrvinError::network("connection refused");
        assert_eq!(err.to_string(), "Network error: connection refused");
    }

    #[test]
    fn display_network_with_a_status_code_appends_the_code() {
        let err = IrvinError::network_with_status("server error", 503);
        assert_eq!(err.to_string(), "Network error: server error (HTTP 503)");
    }

    #[test]
    fn display_network_with_a_url_appends_the_url() {
        let err = IrvinError::network_with_url("timeout", "https://api.example.com/v1");
        assert_eq!(
            err.to_string(),
            "Network error: timeout for https://api.example.com/v1"
        );
    }

    #[test]
    fn display_validation_without_a_field_omits_the_parenthesis() {
        let err = IrvinError::validation("invalid input");
        assert_eq!(err.to_string(), "Validation error: invalid input");
    }

    #[test]
    fn display_validation_with_a_field_appends_the_field() {
        let err = IrvinError::validation_field("required", "workspace_id");
        assert_eq!(
            err.to_string(),
            "Validation error: required (field: workspace_id)"
        );
    }

    #[test]
    fn display_rate_limit_includes_the_remaining_count() {
        let err = IrvinError::rate_limit_exceeded("Daily limit reached", 0);
        assert_eq!(
            err.to_string(),
            "Rate limit exceeded: Daily limit reached (remaining: 0)"
        );
    }

    #[test]
    fn display_internal_includes_the_prefix_and_the_message() {
        let err = IrvinError::internal("invariant broken");
        assert_eq!(err.to_string(), "Internal error: invariant broken");
    }

    #[test]
    fn category_is_distinct_and_stable_for_every_variant() {
        assert_eq!(IrvinError::model_load("x").category(), "model_load");
        assert_eq!(IrvinError::inference("x").category(), "inference");
        assert_eq!(IrvinError::storage("x").category(), "storage");
        assert_eq!(IrvinError::parse("x").category(), "parse");
        assert_eq!(IrvinError::config("x").category(), "config");
        assert_eq!(IrvinError::network("x").category(), "network");
        assert_eq!(IrvinError::validation("x").category(), "validation");
        assert_eq!(
            IrvinError::rate_limit_exceeded("x", 0).category(),
            "rate_limit"
        );
        assert_eq!(IrvinError::internal("x").category(), "internal");
    }

    #[test]
    fn is_retryable_is_true_for_the_transient_variants() {
        assert!(IrvinError::network("timeout").is_retryable());
        assert!(IrvinError::storage("connection lost").is_retryable());
        assert!(IrvinError::inference("model failed").is_retryable());
    }

    #[test]
    fn is_retryable_is_false_for_the_permanent_variants() {
        assert!(!IrvinError::validation("invalid input").is_retryable());
        assert!(!IrvinError::config("missing field").is_retryable());
        assert!(!IrvinError::model_load("not found").is_retryable());
        assert!(!IrvinError::parse("syntax error").is_retryable());
        assert!(!IrvinError::rate_limit_exceeded("limit", 0).is_retryable());
        assert!(!IrvinError::internal("broken").is_retryable());
    }

    #[test]
    fn message_returns_the_same_string_for_every_variant() {
        assert_eq!(IrvinError::model_load("a").message(), "a");
        assert_eq!(IrvinError::inference("b").message(), "b");
        assert_eq!(IrvinError::storage("c").message(), "c");
        assert_eq!(IrvinError::parse("d").message(), "d");
        assert_eq!(IrvinError::config("e").message(), "e");
        assert_eq!(IrvinError::network("f").message(), "f");
        assert_eq!(IrvinError::validation("g").message(), "g");
        assert_eq!(IrvinError::rate_limit_exceeded("h", 1).message(), "h");
        assert_eq!(IrvinError::internal("i").message(), "i");
    }

    #[test]
    fn status_code_is_present_only_on_network_errors() {
        assert_eq!(
            IrvinError::network_with_status("x", 504).status_code(),
            Some(504)
        );
        assert_eq!(IrvinError::network("x").status_code(), None);
        assert_eq!(IrvinError::storage("x").status_code(), None);
    }

    #[test]
    fn field_is_present_only_on_config_and_validation_errors() {
        assert_eq!(
            IrvinError::config_field("x", "timeout").field(),
            Some("timeout")
        );
        assert_eq!(
            IrvinError::validation_field("x", "workspace_id").field(),
            Some("workspace_id")
        );
        assert_eq!(IrvinError::config("x").field(), None);
        assert_eq!(IrvinError::validation("x").field(), None);
        assert_eq!(IrvinError::network("x").field(), None);
    }

    #[test]
    fn remaining_requests_is_present_only_on_rate_limit_errors() {
        assert_eq!(
            IrvinError::rate_limit_exceeded("x", 0).remaining_requests(),
            Some(0)
        );
        assert_eq!(
            IrvinError::rate_limit_exceeded("x", 42).remaining_requests(),
            Some(42)
        );
        assert_eq!(IrvinError::network("x").remaining_requests(), None);
    }

    #[test]
    fn license_error_sets_the_field_to_license_and_prefixes_the_message() {
        let err = IrvinError::license_error("subscription expired");
        assert_eq!(err.category(), "config");
        assert_eq!(err.field(), Some("license"));
        assert!(err.message().starts_with("License error:"));
        assert!(err.message().contains("subscription expired"));
    }

    #[test]
    fn equality_requires_the_same_variant_and_the_same_identity_fields() {
        assert_eq!(IrvinError::model_load("x"), IrvinError::model_load("x"));
        assert_ne!(IrvinError::model_load("x"), IrvinError::model_load("y"));
        assert_ne!(IrvinError::model_load("x"), IrvinError::inference("x"));
    }

    #[test]
    fn equality_ignores_the_source_description() {
        let plain = IrvinError::model_load("test");
        let with_source = IrvinError::model_load_with_source(
            "test",
            std::io::Error::new(std::io::ErrorKind::Other, "io"),
        );
        assert_eq!(plain, with_source);
        assert_eq!(plain.message(), with_source.message());
        assert_ne!(format!("{plain:?}"), format!("{with_source:?}"));
    }

    #[test]
    fn equality_on_parse_requires_the_location_to_match() {
        let a = IrvinError::parse_with_location("x", "a.rs", 1, 2);
        let b = IrvinError::parse_with_location("x", "a.rs", 1, 2);
        let c = IrvinError::parse_with_location("x", "a.rs", 1, 3);
        let d = IrvinError::parse_with_location("x", "b.rs", 1, 2);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }

    #[test]
    fn equality_on_config_and_validation_compares_the_field_too() {
        assert_eq!(
            IrvinError::config_field("x", "a"),
            IrvinError::config_field("x", "a")
        );
        assert_ne!(
            IrvinError::config_field("x", "a"),
            IrvinError::config_field("x", "b")
        );
        // Config and Validation are different variants even when their
        // message and field are identical.
        assert_ne!(
            IrvinError::config_field("x", "a"),
            IrvinError::validation_field("x", "a")
        );
    }

    #[test]
    fn equality_on_network_compares_the_status_code_and_the_url() {
        assert_eq!(
            IrvinError::network_with_status("x", 500),
            IrvinError::network_with_status("x", 500)
        );
        assert_ne!(
            IrvinError::network_with_status("x", 500),
            IrvinError::network_with_status("x", 501)
        );
        assert_ne!(
            IrvinError::network_with_status("x", 500),
            IrvinError::network_with_url("x", "https://example.com")
        );
    }

    #[test]
    fn equality_on_rate_limit_compares_the_remaining_count() {
        assert_eq!(
            IrvinError::rate_limit_exceeded("limit", 0),
            IrvinError::rate_limit_exceeded("limit", 0)
        );
        assert_ne!(
            IrvinError::rate_limit_exceeded("limit", 0),
            IrvinError::rate_limit_exceeded("limit", 5)
        );
    }

    #[test]
    fn from_io_error_produces_a_retryable_storage_error() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "file not found");
        let irvin_err: IrvinError = io_err.into();
        assert_eq!(irvin_err.category(), "storage");
        assert!(irvin_err.is_retryable());
        assert_eq!(irvin_err.message(), "I/O error");
    }

    #[test]
    fn from_url_parse_error_produces_a_config_error_with_the_url_field() {
        let url_err = url::Url::parse("not a url").unwrap_err();
        let irvin_err: IrvinError = url_err.into();
        assert_eq!(irvin_err.category(), "config");
        assert_eq!(irvin_err.field(), Some("url"));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn from_serde_json_error_produces_an_internal_error() {
        let json_err = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
        let irvin_err: IrvinError = json_err.into();
        assert_eq!(irvin_err.category(), "internal");
        assert!(irvin_err.message().contains("JSON serialization"));
    }

    #[test]
    fn from_uuid_error_produces_an_internal_error() {
        let uuid_err = uuid::Uuid::parse_str("not-a-uuid").unwrap_err();
        let irvin_err: IrvinError = uuid_err.into();
        assert_eq!(irvin_err.category(), "internal");
        assert!(irvin_err.message().contains("UUID generation"));
    }

    #[test]
    fn source_is_none_for_every_variant() {
        let variants = vec![
            IrvinError::model_load("a"),
            IrvinError::inference("b"),
            IrvinError::storage("c"),
            IrvinError::parse("d"),
            IrvinError::config("e"),
            IrvinError::network("f"),
            IrvinError::validation("g"),
            IrvinError::rate_limit_exceeded("h", 0),
            IrvinError::internal("i"),
        ];
        for err in variants {
            assert!(
                std::error::Error::source(&err).is_none(),
                "source must be None for {:?}",
                err
            );
        }
    }

    #[test]
    fn error_is_send_and_sync() {
        // The engine returns errors across thread boundaries when it
        // spawns tasks on the multi-threaded runtime. A future change
        // that introduced an Rc or a Cell inside a variant would break
        // the bound and every spawn site would fail to compile.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<IrvinError>();
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_round_trip_preserves_network_status() {
        let err = IrvinError::network_with_status("timeout", 504);
        let json = serde_json::to_string(&err).unwrap();
        let back: IrvinError = serde_json::from_str(&json).unwrap();
        assert_eq!(err, back);
        assert_eq!(back.status_code(), Some(504));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_round_trip_preserves_rate_limit_remaining() {
        let err = IrvinError::rate_limit_exceeded("limit reached", 0);
        let json = serde_json::to_string(&err).unwrap();
        let back: IrvinError = serde_json::from_str(&json).unwrap();
        assert_eq!(err, back);
        assert_eq!(back.remaining_requests(), Some(0));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_round_trip_preserves_parse_location() {
        let err = IrvinError::parse_with_location("bad token", "src/a.rs", 12, 34);
        let json = serde_json::to_string(&err).unwrap();
        let back: IrvinError = serde_json::from_str(&json).unwrap();
        assert_eq!(err, back);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_skips_the_source_description_field() {
        // The source_description is deliberately excluded from the wire
        // format because the upstream error is not serializable in
        // general. The test pins that decision so a future change that
        // removes the skip attribute is caught.
        let err = IrvinError::storage_with_source(
            "failed",
            std::io::Error::new(std::io::ErrorKind::Other, "inner"),
        );
        let json = serde_json::to_string(&err).unwrap();
        assert!(
            !json.contains("source_description"),
            "source_description must not appear in the serialized form, got: {json}"
        );
        assert!(!json.contains("inner"));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_deserializes_a_payload_without_the_source_description() {
        let json = r#"{"Network":{"message":"timeout","status_code":504,"url":null}}"#;
        let err: IrvinError = serde_json::from_str(json).unwrap();
        assert_eq!(err.message(), "timeout");
        assert_eq!(err.status_code(), Some(504));
    }
}
