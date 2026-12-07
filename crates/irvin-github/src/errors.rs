//! Error types for the GitHub integration crate.
//!
//! This module defines the full set of errors that can arise when interacting
//! with the GitHub REST API, verifying webhook signatures, or handling
//! authentication flows. Each variant maps to a specific failure category so
//! that callers can match on the exact condition they need to handle.
//!
//! All variants convert into the platform-wide `IrvinError` type via the
//! `From` implementation, which allows higher layers of the system to treat
//! GitHub failures uniformly alongside every other subsystem error.
//!
//! The `from_octocrab_error` constructor inspects an HTTP status code and
//! produces the most specific `GitHubError` variant available, falling back to
//! the generic `Api` variant when no dedicated mapping exists.
use irvin_core::IrvinError;
use thiserror::Error;

/// Errors produced by the GitHub integration layer.
///
/// The variants cover authentication, authorization, rate limiting, missing
/// resources, webhook integrity, transport failures, and configuration
/// problems. Each one carries enough context to build a meaningful diagnostic
/// message without requiring the caller to inspect internal state.
#[derive(Error, Debug)]
pub enum GitHubError {
    /// A generic GitHub API failure that does not map to a more specific
    /// category. The message typically contains the body returned by the
    /// API or a transport-level description of what went wrong.
    #[error("GitHub API error: {0}")]
    Api(String),
    /// The credentials supplied to the GitHub API were rejected or are
    /// missing entirely. This covers expired tokens, revoked installations,
    /// and malformed JWTs used during the App authentication flow.
    #[error("Authentication failed: {0}")]
    Auth(String),
    /// The GitHub rate limiter rejected the request. The carried value is the
    /// number of seconds the caller should wait before retrying.
    #[error("Rate limit exceeded: retry after {0} seconds")]
    RateLimit(u64),
    /// The requested repository does not exist or is not visible to the
    /// authenticated identity. The tuple carries the owner and repository
    /// name that produced the failure.
    #[error("Repository not found: {0}/{1}")]
    RepoNotFound(String, String),
    /// No pull request with the given number exists in the target repository.
    #[error("Pull request not found: #{0}")]
    PullRequestNotFound(u64),
    /// The authenticated identity lacks permission to perform the requested
    /// operation on the target resource.
    #[error("Access denied: {0}")]
    AccessDenied(String),
    /// An incoming webhook payload failed HMAC-SHA256 signature verification
    /// and must be discarded.
    #[error("Webhook signature verification failed")]
    InvalidSignature,
    /// An underlying filesystem or stream operation failed while the GitHub
    /// client was reading or writing data.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// A DNS resolution failure, connection timeout, or TLS handshake error
    /// prevented the request from reaching the GitHub API.
    #[error("Network error: {0}")]
    Network(String),
    /// The client was constructed with incomplete or invalid settings, for
    /// example a missing private key or an empty repository name.
    #[error("Configuration error: {0}")]
    Config(String),
}

impl GitHubError {
    /// Builds the most specific `GitHubError` variant for a given HTTP
    /// response status.
    ///
    /// When the status code is `None` or does not match a known mapping the
    /// error falls back to the generic `Api` variant so that callers always
    /// receive a usable value rather than having to handle an `Option`.
    ///
    /// The status mappings follow the conventions documented in the GitHub
    /// REST API reference. A 401 signals bad or missing credentials, a 403
    /// signals insufficient permissions, a 404 signals a missing resource,
    /// and a 429 signals that the rate limit has been hit. Any other code,
    /// including server-side 5xx responses, maps to `Api`.
    pub fn from_octocrab_error<E: std::fmt::Display>(err: E, status: Option<u16>) -> Self {
        match status {
            Some(401) => GitHubError::Auth(format!("Unauthorized: {}", err)),
            Some(403) => GitHubError::AccessDenied(format!("Forbidden: {}", err)),
            Some(404) => GitHubError::RepoNotFound(
                "unknown".to_string(),
                "unknown".to_string(),
            ),
            Some(429) => GitHubError::RateLimit(60),
            _ => GitHubError::Api(format!("{}", err)),
        }
    }
}

/// Converts a GitHub-specific error into the platform-wide `IrvinError` so
/// that the rest of the system does not need to know about GitHub internals.
///
/// Authentication, missing resources, access control, signature, and
/// configuration problems all surface as `IrvinError::config` because they
/// represent conditions the operator can fix by adjusting credentials or
/// settings. Transport and rate-limit failures surface as
/// `IrvinError::network` because they are transient and safe to retry. I/O
/// failures keep their source error attached so the full causal chain is
/// preserved in logs.
impl From<GitHubError> for IrvinError {
    fn from(err: GitHubError) -> Self {
        match err {
            GitHubError::Api(msg) => IrvinError::network(msg),
            GitHubError::Auth(msg) => {
                IrvinError::config(format!("GitHub auth: {}", msg))
            }
            GitHubError::RateLimit(secs) => IrvinError::network(format!(
                "GitHub rate limit exceeded. Retry after {} seconds",
                secs
            )),
            GitHubError::RepoNotFound(owner, repo) => {
                IrvinError::config(format!("Repository not found: {}/{}", owner, repo))
            }
            GitHubError::PullRequestNotFound(num) => {
                IrvinError::config(format!("Pull request #{} not found", num))
            }
            GitHubError::AccessDenied(msg) => {
                IrvinError::config(format!("GitHub access denied: {}", msg))
            }
            GitHubError::InvalidSignature => {
                IrvinError::config("GitHub webhook signature verification failed")
            }
            GitHubError::Io(e) => {
                IrvinError::storage_with_source("GitHub I/O error", e)
            }
            GitHubError::Network(msg) => IrvinError::network(msg),
            GitHubError::Config(msg) => {
                IrvinError::config(format!("GitHub config: {}", msg))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_variant_displays_message() {
        let err = GitHubError::Api("something broke".to_string());
        assert_eq!(err.to_string(), "GitHub API error: something broke");
    }

    #[test]
    fn auth_variant_displays_message() {
        let err = GitHubError::Auth("token expired".to_string());
        assert_eq!(err.to_string(), "Authentication failed: token expired");
    }

    #[test]
    fn rate_limit_variant_displays_retry_seconds() {
        let err = GitHubError::RateLimit(120);
        assert_eq!(
            err.to_string(),
            "Rate limit exceeded: retry after 120 seconds"
        );
    }

    #[test]
    fn repo_not_found_variant_displays_owner_and_repo() {
        let err = GitHubError::RepoNotFound("acme".to_string(), "widgets".to_string());
        assert_eq!(err.to_string(), "Repository not found: acme/widgets");
    }

    #[test]
    fn pull_request_not_found_variant_displays_number() {
        let err = GitHubError::PullRequestNotFound(42);
        assert_eq!(err.to_string(), "Pull request not found: #42");
    }

    #[test]
    fn access_denied_variant_displays_message() {
        let err = GitHubError::AccessDenied("insufficient scope".to_string());
        assert_eq!(err.to_string(), "Access denied: insufficient scope");
    }

    #[test]
    fn invalid_signature_variant_displays_fixed_message() {
        let err = GitHubError::InvalidSignature;
        assert_eq!(
            err.to_string(),
            "Webhook signature verification failed"
        );
    }

    #[test]
    fn network_variant_displays_message() {
        let err = GitHubError::Network("connection reset".to_string());
        assert_eq!(err.to_string(), "Network error: connection reset");
    }

    #[test]
    fn config_variant_displays_message() {
        let err = GitHubError::Config("missing private key".to_string());
        assert_eq!(err.to_string(), "Configuration error: missing private key");
    }

    #[test]
    fn io_variant_converts_from_std_io_error() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "gone");
        let err: GitHubError = io_err.into();
        assert!(matches!(err, GitHubError::Io(_)));
        assert!(err.to_string().contains("gone"));
    }

    #[test]
    fn from_octocrab_maps_401_to_auth() {
        let err = GitHubError::from_octocrab_error("bad token", Some(401));
        match err {
            GitHubError::Auth(msg) => assert!(msg.contains("bad token")),
            other => panic!("expected Auth, got {:?}", other),
        }
    }

    #[test]
    fn from_octocrab_maps_403_to_access_denied() {
        let err = GitHubError::from_octocrab_error("no scope", Some(403));
        match err {
            GitHubError::AccessDenied(msg) => assert!(msg.contains("no scope")),
            other => panic!("expected AccessDenied, got {:?}", other),
        }
    }

    #[test]
    fn from_octocrab_maps_404_to_repo_not_found() {
        let err = GitHubError::from_octocrab_error("missing", Some(404));
        assert!(matches!(err, GitHubError::RepoNotFound(_, _)));
    }

    #[test]
    fn from_octocrab_maps_429_to_rate_limit() {
        let err = GitHubError::from_octocrab_error("slow down", Some(429));
        match err {
            GitHubError::RateLimit(secs) => assert_eq!(secs, 60),
            other => panic!("expected RateLimit, got {:?}", other),
        }
    }

    #[test]
    fn from_octocrab_falls_back_to_api_for_unknown_status() {
        let err = GitHubError::from_octocrab_error("boom", Some(500));
        match err {
            GitHubError::Api(msg) => assert!(msg.contains("boom")),
            other => panic!("expected Api, got {:?}", other),
        }
    }

    #[test]
    fn from_octocrab_falls_back_to_api_when_status_is_none() {
        let err = GitHubError::from_octocrab_error("timeout", None);
        match err {
            GitHubError::Api(msg) => assert!(msg.contains("timeout")),
            other => panic!("expected Api, got {:?}", other),
        }
    }

    #[test]
    fn github_error_converts_to_irvin_network_for_api() {
        let irvin: IrvinError = GitHubError::Api("down".to_string()).into();
        assert!(matches!(irvin, IrvinError::Network { .. }));
    }

    #[test]
    fn github_error_converts_to_irvin_config_for_auth() {
        let irvin: IrvinError = GitHubError::Auth("expired".to_string()).into();
        assert!(matches!(irvin, IrvinError::Config { .. }));
    }

    #[test]
    fn github_error_converts_to_irvin_network_for_rate_limit() {
        let irvin: IrvinError = GitHubError::RateLimit(30).into();
        assert!(matches!(irvin, IrvinError::Network { .. }));
    }

    #[test]
    fn github_error_converts_to_irvin_config_for_repo_not_found() {
        let irvin: IrvinError = GitHubError::RepoNotFound(
            "acme".to_string(),
            "lib".to_string(),
        )
        .into();
        assert!(matches!(irvin, IrvinError::Config { .. }));
    }

    #[test]
    fn github_error_converts_to_irvin_config_for_pr_not_found() {
        let irvin: IrvinError = GitHubError::PullRequestNotFound(7).into();
        assert!(matches!(irvin, IrvinError::Config { .. }));
    }

    #[test]
    fn github_error_converts_to_irvin_config_for_access_denied() {
        let irvin: IrvinError =
            GitHubError::AccessDenied("forbidden".to_string()).into();
        assert!(matches!(irvin, IrvinError::Config { .. }));
    }

    #[test]
    fn github_error_converts_to_irvin_config_for_invalid_signature() {
        let irvin: IrvinError = GitHubError::InvalidSignature.into();
        assert!(matches!(irvin, IrvinError::Config { .. }));
    }

    #[test]
    fn github_error_converts_to_irvin_storage_for_io() {
        let io_err = std::io::Error::new(std::io::ErrorKind::BrokenPipe, "pipe");
        let irvin: IrvinError = GitHubError::Io(io_err).into();
        assert!(matches!(irvin, IrvinError::Storage { .. }));
    }

    #[test]
    fn github_error_converts_to_irvin_network_for_network() {
        let irvin: IrvinError =
            GitHubError::Network("dns fail".to_string()).into();
        assert!(matches!(irvin, IrvinError::Network { .. }));
    }

    #[test]
    fn github_error_converts_to_irvin_config_for_config() {
        let irvin: IrvinError =
            GitHubError::Config("bad key".to_string()).into();
        assert!(matches!(irvin, IrvinError::Config { .. }));
    }
}
