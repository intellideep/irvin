//! GitHub webhook signature verification and event parsing.
//!
//! This module handles the two critical steps required to securely process
//! incoming GitHub webhook deliveries. First, the HMAC-SHA256 signature
//! carried in the X-Hub-Signature-256 header is verified against the raw
//! request body using the shared webhook secret. Second, the verified JSON
//! payload is deserialized into a strongly typed enum that the rest of the
//! platform can pattern-match on without dealing with raw JSON.
//!
//! Signature verification uses a constant-time comparison internally to
//! prevent timing side-channel attacks that could allow an attacker to
//! forge valid signatures byte by byte.
//!
//! The webhook secret is configured in the GitHub App or repository settings
//! and must be stored securely via the platform secrets manager. It is never
//! logged or included in error messages.

use crate::errors::GitHubError;
use irvin_core::Result;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use tracing::debug;

type HmacSha256 = Hmac<Sha256>;

/// A GitHub webhook event after signature verification.
///
/// GitHub delivers many event types, but the Irvin platform only acts on
/// those related to continuous integration status. All other event types
/// are captured by the Unknown variant and can be safely ignored or logged
/// for auditing purposes.
///
/// The serde tag attribute maps the event_type field present in the GitHub
/// delivery payload to the appropriate variant. The other attribute ensures
/// that unrecognized event types deserialize into Unknown rather than
/// producing a hard error.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event_type")]
pub enum WebhookEvent {
    /// A check suite was created, rerequested, or completed. Check suites
    /// group multiple check runs that share the same commit and branch.
    #[serde(rename = "check_suite")]
    CheckSuite {
        /// The full check suite payload from the GitHub delivery.
        check_suite: CheckSuitePayload,
    },

    /// A single check run was created, updated, or completed within a
    /// check suite. This provides finer-grained status than the suite level.
    #[serde(rename = "check_run")]
    CheckRun {
        /// The full check run payload from the GitHub delivery.
        check_run: CheckRunPayload,
    },

    /// A commit status was created or updated. This is the legacy status
    /// API that predates check suites and is still used by some CI systems.
    #[serde(rename = "status")]
    Status {
        /// The state of the status, one of error, failure, pending, or success.
        state: String,
        /// The SHA of the commit this status applies to.
        sha: String,
        /// An optional human-readable description of the status.
        description: Option<String>,
    },

    /// An event type that the platform does not currently handle. These
    /// are deserialized successfully but carry no actionable data.
    #[serde(other)]
    Unknown,
}

/// The payload of a check_suite webhook event.
///
/// This struct captures only the fields that the Irvin platform needs to
/// decide whether a commit is safe to merge. The full GitHub schema
/// contains many more fields that are intentionally omitted to keep
/// deserialization lightweight.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckSuitePayload {
    /// The unique identifier of the check suite.
    pub id: u64,
    /// The current status of the suite, typically queued, in_progress, or completed.
    pub status: String,
    /// The final conclusion once the suite completes. This is None while
    /// the suite is still running.
    pub conclusion: Option<String>,
    /// The SHA of the head commit that triggered this suite.
    pub head_sha: String,
}

/// The payload of a check_run webhook event.
///
/// Check runs represent individual CI jobs within a check suite. Each run
/// reports its own status and conclusion independently.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckRunPayload {
    /// The unique identifier of the check run.
    pub id: u64,
    /// The current status of the run, typically queued, in_progress, or completed.
    pub status: String,
    /// The final conclusion once the run completes. This is None while
    /// the run is still in progress.
    pub conclusion: Option<String>,
    /// The SHA of the head commit that this run validates.
    pub head_sha: String,
    /// The name of the check run, usually the CI job name.
    pub name: String,
}

/// Verifies the HMAC-SHA256 signature of a GitHub webhook delivery.
///
/// GitHub signs every webhook payload with the configured secret and
/// includes the result in the X-Hub-Signature-256 header using the
/// format sha256=<hex digest>. This function recomputes the expected
/// signature and compares it against the provided value using a
/// constant-time comparison to prevent timing attacks.
///
/// Returns Ok(true) when the signature is valid. Returns an
/// InvalidSignature error when the format is wrong or the digest does
/// not match. Returns an Api error only if the HMAC initialization
/// itself fails, which should not happen with a non-empty secret.
pub fn verify_webhook_signature(payload: &[u8], signature: &str, secret: &str) -> Result<bool> {
    debug!("Verifying webhook signature");

    if !signature.starts_with("sha256=") {
        return Err(GitHubError::InvalidSignature.into());
    }

    let signature_hex = &signature[7..];

    let mut mac = HmacSha256::new_from_slice(secret.as_bytes())
        .map_err(|e| GitHubError::Api(format!("Failed to create HMAC: {}", e)))?;

    mac.update(payload);

    let computed_bytes = mac.finalize().into_bytes();

    let provided_bytes = hex::decode(signature_hex).map_err(|_| {
        debug!("Signature hex decode failed");
        GitHubError::InvalidSignature
    })?;

    if computed_bytes.len() != provided_bytes.len() {
        debug!("Signature length mismatch");
        return Err(GitHubError::InvalidSignature.into());
    }

    let mut diff: u8 = 0;
    for (a, b) in computed_bytes.iter().zip(provided_bytes.iter()) {
        diff |= a ^ b;
    }

    if diff != 0 {
        debug!("Signature mismatch detected");
        return Err(GitHubError::InvalidSignature.into());
    }

    debug!("Webhook signature verified");
    Ok(true)
}

/// Parses a verified webhook payload into a typed event.
///
/// This function should only be called after the signature has been
/// verified. Calling it on unverified data is unsafe because the
/// resulting event cannot be trusted.
///
/// Unrecognized event types are deserialized into WebhookEvent::Unknown
/// rather than producing an error, allowing the platform to gracefully
/// ignore events it does not handle.
pub fn parse_webhook_event(payload: &[u8]) -> Result<WebhookEvent> {
    let event: WebhookEvent = serde_json::from_slice(payload)
        .map_err(|e| GitHubError::Api(format!("Failed to parse webhook: {}", e)))?;

    Ok(event)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compute_valid_signature(payload: &[u8], secret: &str) -> String {
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).expect("valid key");
        mac.update(payload);
        format!("sha256={}", hex::encode(mac.finalize().into_bytes()))
    }

    #[test]
    fn verify_accepts_valid_signature() {
        let payload = b"test payload";
        let secret = "test_secret";
        let signature = compute_valid_signature(payload, secret);

        let result = verify_webhook_signature(payload, &signature, secret);
        assert!(result.is_ok());
        assert!(result.unwrap());
    }

    #[test]
    fn verify_accepts_valid_signature_with_large_payload() {
        let payload = vec![0xABu8; 65536];
        let secret = "production_webhook_secret_key";
        let signature = compute_valid_signature(&payload, secret);

        let result = verify_webhook_signature(&payload, &signature, secret);
        assert!(result.is_ok());
        assert!(result.unwrap());
    }

    #[test]
    fn verify_accepts_valid_signature_with_empty_payload() {
        let payload = b"";
        let secret = "secret";
        let signature = compute_valid_signature(payload, secret);

        let result = verify_webhook_signature(payload, &signature, secret);
        assert!(result.is_ok());
        assert!(result.unwrap());
    }

    #[test]
    fn verify_rejects_missing_sha256_prefix() {
        let payload = b"test payload";
        let secret = "test_secret";
        let signature = compute_valid_signature(payload, secret);
        let stripped = &signature[7..];

        let result = verify_webhook_signature(payload, stripped, secret);
        assert!(result.is_err());
    }

    #[test]
    fn verify_rejects_wrong_prefix() {
        let payload = b"test payload";
        let secret = "test_secret";
        let signature = "sha1=abcdef1234567890";

        let result = verify_webhook_signature(payload, signature, secret);
        assert!(result.is_err());
    }

    #[test]
    fn verify_rejects_tampered_payload() {
        let original_payload = b"original payload";
        let tampered_payload = b"tampered payload";
        let secret = "test_secret";
        let signature = compute_valid_signature(original_payload, secret);

        let result = verify_webhook_signature(tampered_payload, &signature, secret);
        assert!(result.is_err());
    }

    #[test]
    fn verify_rejects_wrong_secret() {
        let payload = b"test payload";
        let correct_secret = "correct_secret";
        let wrong_secret = "wrong_secret";
        let signature = compute_valid_signature(payload, correct_secret);

        let result = verify_webhook_signature(payload, &signature, wrong_secret);
        assert!(result.is_err());
    }

    #[test]
    fn verify_rejects_invalid_hex_characters() {
        let payload = b"test payload";
        let secret = "test_secret";
        let signature = "sha256=zzzz_not_valid_hex_zzzz";

        let result = verify_webhook_signature(payload, signature, secret);
        assert!(result.is_err());
    }

    #[test]
    fn verify_rejects_truncated_signature() {
        let payload = b"test payload";
        let secret = "test_secret";
        let full_signature = compute_valid_signature(payload, secret);
        let truncated = &full_signature[..full_signature.len() - 10];

        let result = verify_webhook_signature(payload, truncated, secret);
        assert!(result.is_err());
    }

    #[test]
    fn verify_rejects_empty_signature_after_prefix() {
        let payload = b"test payload";
        let secret = "test_secret";

        let result = verify_webhook_signature(payload, "sha256=", secret);
        assert!(result.is_err());
    }

    #[test]
    fn parse_check_suite_event() {
        let payload = r#"{
            "event_type": "check_suite",
            "check_suite": {
                "id": 123,
                "status": "completed",
                "conclusion": "success",
                "head_sha": "abc123def456"
            }
        }"#;

        let event = parse_webhook_event(payload.as_bytes());
        assert!(event.is_ok());

        match event.unwrap() {
            WebhookEvent::CheckSuite { check_suite } => {
                assert_eq!(check_suite.id, 123);
                assert_eq!(check_suite.status, "completed");
                assert_eq!(check_suite.conclusion, Some("success".to_string()));
                assert_eq!(check_suite.head_sha, "abc123def456");
            }
            _ => panic!("Expected CheckSuite event"),
        }
    }

    #[test]
    fn parse_check_suite_event_without_conclusion() {
        let payload = r#"{
            "event_type": "check_suite",
            "check_suite": {
                "id": 456,
                "status": "in_progress",
                "conclusion": null,
                "head_sha": "deadbeef"
            }
        }"#;

        let event = parse_webhook_event(payload.as_bytes()).unwrap();
        match event {
            WebhookEvent::CheckSuite { check_suite } => {
                assert_eq!(check_suite.id, 456);
                assert_eq!(check_suite.status, "in_progress");
                assert_eq!(check_suite.conclusion, None);
            }
            _ => panic!("Expected CheckSuite event"),
        }
    }

    #[test]
    fn parse_check_run_event() {
        let payload = r#"{
            "event_type": "check_run",
            "check_run": {
                "id": 789,
                "status": "completed",
                "conclusion": "failure",
                "head_sha": "cafebabe",
                "name": "cargo-test"
            }
        }"#;

        let event = parse_webhook_event(payload.as_bytes()).unwrap();
        match event {
            WebhookEvent::CheckRun { check_run } => {
                assert_eq!(check_run.id, 789);
                assert_eq!(check_run.status, "completed");
                assert_eq!(check_run.conclusion, Some("failure".to_string()));
                assert_eq!(check_run.head_sha, "cafebabe");
                assert_eq!(check_run.name, "cargo-test");
            }
            _ => panic!("Expected CheckRun event"),
        }
    }

    #[test]
    fn parse_status_event() {
        let payload = r#"{
            "event_type": "status",
            "state": "success",
            "sha": "abc123",
            "description": "All checks passed"
        }"#;

        let event = parse_webhook_event(payload.as_bytes()).unwrap();
        match event {
            WebhookEvent::Status { state, sha, description } => {
                assert_eq!(state, "success");
                assert_eq!(sha, "abc123");
                assert_eq!(description, Some("All checks passed".to_string()));
            }
            _ => panic!("Expected Status event"),
        }
    }

    #[test]
    fn parse_status_event_without_description() {
        let payload = r#"{
            "event_type": "status",
            "state": "pending",
            "sha": "def456",
            "description": null
        }"#;

        let event = parse_webhook_event(payload.as_bytes()).unwrap();
        match event {
            WebhookEvent::Status { state, sha, description } => {
                assert_eq!(state, "pending");
                assert_eq!(sha, "def456");
                assert_eq!(description, None);
            }
            _ => panic!("Expected Status event"),
        }
    }

    #[test]
    fn parse_unknown_event_type() {
        let payload = r#"{
            "event_type": "push",
            "ref": "refs/heads/main",
            "commits": []
        }"#;

        let event = parse_webhook_event(payload.as_bytes()).unwrap();
        assert!(matches!(event, WebhookEvent::Unknown));
    }

    #[test]
    fn parse_unrecognized_event_type_returns_unknown() {
        let payload = r#"{"event_type": "push", "ref": "refs/heads/main"}"#;

        let event = parse_webhook_event(payload.as_bytes()).unwrap();
        assert!(matches!(event, WebhookEvent::Unknown));
    }

    #[test]
    fn parse_payload_without_event_type_returns_error() {
        let payload = r#"{"some_random_field": true}"#;

        let result = parse_webhook_event(payload.as_bytes());
        assert!(result.is_err());
    }

    #[test]
    fn parse_invalid_json_returns_error() {
        let payload = b"this is not valid json {{{";

        let result = parse_webhook_event(payload);
        assert!(result.is_err());
    }

    #[test]
    fn parse_empty_payload_returns_error() {
        let payload = b"";

        let result = parse_webhook_event(payload);
        assert!(result.is_err());
    }

    #[test]
    fn parse_missing_required_fields_returns_error() {
        let payload = r#"{
            "event_type": "check_suite",
            "check_suite": {
                "id": 123
            }
        }"#;

        let result = parse_webhook_event(payload.as_bytes());
        assert!(result.is_err());
    }

    #[test]
    fn signature_is_deterministic_for_same_input() {
        let payload = b"deterministic payload";
        let secret = "fixed_secret";

        let sig1 = compute_valid_signature(payload, secret);
        let sig2 = compute_valid_signature(payload, secret);
        assert_eq!(sig1, sig2);
    }

    #[test]
    fn different_payloads_produce_different_signatures() {
        let secret = "same_secret";
        let sig1 = compute_valid_signature(b"payload one", secret);
        let sig2 = compute_valid_signature(b"payload two", secret);
        assert_ne!(sig1, sig2);
    }

    #[test]
    fn different_secrets_produce_different_signatures() {
        let payload = b"same payload";
        let sig1 = compute_valid_signature(payload, "secret_a");
        let sig2 = compute_valid_signature(payload, "secret_b");
        assert_ne!(sig1, sig2);
    }

    #[test]
    fn round_trip_check_suite_serialization() {
        let event = WebhookEvent::CheckSuite {
            check_suite: CheckSuitePayload {
                id: 42,
                status: "completed".to_string(),
                conclusion: Some("success".to_string()),
                head_sha: "abcdef".to_string(),
            },
        };

        let serialized = serde_json::to_string(&event).expect("serialize");
        let deserialized: WebhookEvent =
            serde_json::from_str(&serialized).expect("deserialize");

        match deserialized {
            WebhookEvent::CheckSuite { check_suite } => {
                assert_eq!(check_suite.id, 42);
                assert_eq!(check_suite.conclusion, Some("success".to_string()));
            }
            _ => panic!("Expected CheckSuite after round trip"),
        }
    }

    #[test]
    fn round_trip_check_run_serialization() {
        let event = WebhookEvent::CheckRun {
            check_run: CheckRunPayload {
                id: 99,
                status: "in_progress".to_string(),
                conclusion: None,
                head_sha: "123abc".to_string(),
                name: "build".to_string(),
            },
        };

        let serialized = serde_json::to_string(&event).expect("serialize");
        let deserialized: WebhookEvent =
            serde_json::from_str(&serialized).expect("deserialize");

        match deserialized {
            WebhookEvent::CheckRun { check_run } => {
                assert_eq!(check_run.id, 99);
                assert_eq!(check_run.name, "build");
                assert_eq!(check_run.conclusion, None);
            }
            _ => panic!("Expected CheckRun after round trip"),
        }
    }

    #[test]
    fn webhook_event_debug_does_not_panic() {
        let event = WebhookEvent::Unknown;
        let debug_str = format!("{:?}", event);
        assert!(debug_str.contains("Unknown"));
    }

    #[test]
    fn check_suite_payload_clone_is_independent() {
        let original = CheckSuitePayload {
            id: 1,
            status: "queued".to_string(),
            conclusion: None,
            head_sha: "aaa".to_string(),
        };
        let mut cloned = original.clone();
        cloned.status = "completed".to_string();

        assert_eq!(original.status, "queued");
        assert_eq!(cloned.status, "completed");
    }
}
