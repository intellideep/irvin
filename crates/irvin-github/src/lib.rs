//! GitHub integration layer for the Irvin.
//!
//! This crate provides a complete client for interacting with the GitHub REST
//! API through GitHub App authentication. It covers pull request lifecycle
//! management, check suite inspection, issue commenting, and webhook payload
//! verification.
//!
//! The primary entry point is `GitHubClient`, which handles JWT generation,
//! installation token exchange, and all subsequent API calls against a
//! specific repository. Credentials can be supplied explicitly or resolved
//! from the OS keychain via the companion `irvin-config` secrets manager.
//!
//! Webhook consumers should use `verify_webhook_signature` to validate the
//! HMAC-SHA256 signature delivered in the `X-Hub-Signature-256` header
//! before parsing the payload into a `WebhookEvent`.
//!
//! All error conditions are represented by `GitHubError`, which converts
//! transparently into the platform-wide `IrvinError` type so that callers
//! outside this crate do not need to depend on GitHub-specific variants.
pub mod client;
pub mod errors;
pub mod types;
pub mod webhook;

pub use client::GitHubClient;
pub use errors::GitHubError;
pub use types::{
    CheckConclusion, CheckStatus, CheckSuite, CreatePullRequest, PullRequest,
    PullRequestComment, PullRequestState,
};
pub use webhook::{verify_webhook_signature, WebhookEvent};

/// The version of this crate, read from the Cargo manifest at compile time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_not_empty() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn version_follows_semver_shape() {
        let parts: Vec<&str> = VERSION.split('.').collect();
        assert!(
            parts.len() >= 2,
            "expected at least major.minor, got '{}'",
            VERSION
        );
        for part in &parts {
            assert!(
                part.chars().all(|c| c.is_ascii_digit()),
                "non-numeric segment '{}' in version '{}'",
                part,
                VERSION
            );
        }
    }

    #[test]
    fn public_reexports_are_accessible() {
        // Verify that every re-exported symbol resolves at compile time.
        // These bindings are intentionally unused at runtime; the test
        // passes if the module compiles.
        let _client: fn() -> Option<GitHubClient> = || None;
        let _error: fn() -> Option<GitHubError> = || None;
        let _check_conclusion: fn() -> Option<CheckConclusion> = || None;
        let _check_status: fn() -> Option<CheckStatus> = || None;
        let _check_suite: fn() -> Option<CheckSuite> = || None;
        let _create_pr: fn() -> Option<CreatePullRequest> = || None;
        let _pull_request: fn() -> Option<PullRequest> = || None;
        let _pr_comment: fn() -> Option<PullRequestComment> = || None;
        let _pr_state: fn() -> Option<PullRequestState> = || None;
        let _webhook_event: fn() -> Option<WebhookEvent> = || None;
    }

    #[test]
    fn pull_request_state_display_is_stable() {
        assert_eq!(PullRequestState::Open.to_string(), "open");
        assert_eq!(PullRequestState::Closed.to_string(), "closed");
        assert_eq!(PullRequestState::Merged.to_string(), "merged");
    }

    #[test]
    fn check_conclusion_display_is_stable() {
        assert_eq!(CheckConclusion::Success.to_string(), "success");
        assert_eq!(CheckConclusion::Failure.to_string(), "failure");
        assert_eq!(CheckConclusion::Neutral.to_string(), "neutral");
        assert_eq!(CheckConclusion::Cancelled.to_string(), "cancelled");
        assert_eq!(CheckConclusion::TimedOut.to_string(), "timed_out");
        assert_eq!(CheckConclusion::ActionRequired.to_string(), "action_required");
    }

    #[test]
    fn webhook_signature_rejects_invalid_format() {
        let payload = b"test payload";
        let secret = "test-secret";
        let bad_signature = "sha1=abc123";
        let result = verify_webhook_signature(payload, bad_signature, secret);
        assert!(result.is_err());
    }

    #[test]
    fn webhook_signature_rejects_tampered_payload() {
        let secret = "my-webhook-secret";
        let original_payload = b"{\"event\":\"push\"}";
        let tampered_payload = b"{\"event\":\"delete\"}";

        // Compute a valid signature for the original payload.
        use hmac::{Hmac, Mac};
        use sha2::Sha256;
        let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(original_payload);
        let valid_hex = hex::encode(mac.finalize().into_bytes());
        let valid_signature = format!("sha256={}", valid_hex);

        // The valid signature must fail against a tampered payload.
        let result = verify_webhook_signature(tampered_payload, &valid_signature, secret);
        assert!(result.is_err());
    }

    #[test]
    fn webhook_signature_accepts_valid_payload() {
        let secret = "my-webhook-secret";
        let payload = b"{\"event\":\"push\"}";

        use hmac::{Hmac, Mac};
        use sha2::Sha256;
        let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(payload);
        let valid_hex = hex::encode(mac.finalize().into_bytes());
        let valid_signature = format!("sha256={}", valid_hex);

        let result = verify_webhook_signature(payload, &valid_signature, secret);
        assert!(result.is_ok());
    }

    #[test]
    fn github_error_converts_to_irvin_error() {
        let err = GitHubError::Api("something went wrong".to_string());
        let irvin_err: irvin_core::IrvinError = err.into();
        let message = irvin_err.message();
        assert!(message.contains("something went wrong"));
    }

    #[test]
    fn github_error_from_octocrab_maps_status_codes() {
        let err = GitHubError::from_octocrab_error("unauthorized", Some(401));
        assert!(matches!(err, GitHubError::Auth(_)));

        let err = GitHubError::from_octocrab_error("forbidden", Some(403));
        assert!(matches!(err, GitHubError::AccessDenied(_)));

        let err = GitHubError::from_octocrab_error("not found", Some(404));
        assert!(matches!(err, GitHubError::RepoNotFound(_, _)));

        let err = GitHubError::from_octocrab_error("rate limited", Some(429));
        assert!(matches!(err, GitHubError::RateLimit(60)));

        let err = GitHubError::from_octocrab_error("server error", Some(500));
        assert!(matches!(err, GitHubError::Api(_)));

        let err = GitHubError::from_octocrab_error("unknown", None);
        assert!(matches!(err, GitHubError::Api(_)));
    }

    #[test]
    fn create_pull_request_struct_constructs_correctly() {
        let pr = CreatePullRequest {
            title: "Add feature X".to_string(),
            body: "This PR adds feature X.".to_string(),
            head: "feature-x".to_string(),
            base: "main".to_string(),
            draft: true,
        };
        assert_eq!(pr.title, "Add feature X");
        assert_eq!(pr.head, "feature-x");
        assert_eq!(pr.base, "main");
        assert!(pr.draft);
    }
}
