//! GitHub API client using octocrab with GitHub App authentication.
//!
//! This module provides a high-level interface for interacting with the GitHub API
//! using GitHub App credentials. The client authenticates as the Irvin Bot using
//! JWT-based authentication to obtain installation access tokens, ensuring all
//! actions are performed exclusively by the GitHub App rather than human users
//! with personal tokens.
//!
//! All configuration values (API base URL, secret key names, JWT lifetime) are
//! sourced from the centralized GitHubSubsystemConfig, ensuring consistency
//! across the entire application and allowing runtime overrides without code
//! changes.

use crate::errors::GitHubError;
use crate::types::{
    CheckConclusion, CheckStatus, CheckSuite, CreatePullRequest, MergeMethod, MergeResult,
    PullRequest, PullRequestComment, PullRequestState,
};
use chrono::Utc;
use http::header::HeaderName;
use http_body_util::BodyExt;
use irvin_config::{GitHubSubsystemConfig, SecretsManager};
use irvin_core::{IrvinError, Result};
use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
use octocrab::Octocrab;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, info};

/// JWT claims for GitHub App authentication, containing the issuer (app ID),
/// issued-at timestamp, and expiration timestamp as required by the GitHub API.
#[derive(Debug, Serialize, Deserialize)]
struct Claims {
    iss: String,
    iat: i64,
    exp: i64,
}

/// GitHub API client for interacting with repositories using GitHub App authentication.
///
/// This client uses JWT-based authentication with GitHub App credentials to obtain
/// installation access tokens. All operations are performed as the authenticated
/// GitHub App, not as a human user. Configuration values are sourced from
/// GitHubSubsystemConfig to ensure consistency with the rest of the application.
#[derive(Debug, Clone)]
pub struct GitHubClient {
    client: Arc<Octocrab>,
    owner: String,
    repo: String,
    config: GitHubSubsystemConfig,
}

impl GitHubClient {
    /// Creates a new GitHub client from GitHub App credentials using the default
    /// subsystem configuration.
    ///
    /// Uses JWT-based authentication with the GitHub App private key to obtain
    /// an installation access token. This ensures all actions are performed as
    /// the Bot rather than a human user.
    ///
    /// Returns an error if the credentials are invalid or if the authentication
    /// flow fails at any step.
    pub async fn new(
        app_id: &str,
        installation_id: &str,
        private_key: &str,
        owner: &str,
        repo: &str,
    ) -> Result<Self> {
        Self::with_config(
            app_id,
            installation_id,
            private_key,
            owner,
            repo,
            GitHubSubsystemConfig::default(),
        )
        .await
    }

    /// Creates a new GitHub client with a custom subsystem configuration.
    ///
    /// This method allows full customization of the GitHub API endpoint, JWT
    /// lifetime, and secret key names through the provided configuration. The
    /// default lifetime is 10 minutes, which is sufficient for most operations.
    pub async fn with_config(
        app_id: &str,
        installation_id: &str,
        private_key: &str,
        owner: &str,
        repo: &str,
        config: GitHubSubsystemConfig,
    ) -> Result<Self> {
        let app_id_num: u64 = app_id.parse().map_err(|_| {
            GitHubError::Auth("Invalid App ID: must be a numeric value".to_string())
        })?;

        let installation_id_num: u64 = installation_id.parse().map_err(|_| {
            GitHubError::Auth("Invalid Installation ID: must be a numeric value".to_string())
        })?;

        let jwt_token = Self::generate_jwt_with_lifetime(
            app_id_num,
            private_key,
            config.jwt_lifetime_secs,
        )?;

        let base_client = Self::build_base_client(&config.api_base_url, &jwt_token)?;
        let token = Self::get_installation_token(&base_client, installation_id_num).await?;
        let client = Self::build_authenticated_client(&config.api_base_url, &token)?;

        info!(
            "GitHub App client initialized for {}/{} (App: {}, Installation: {})",
            owner, repo, app_id, installation_id
        );

        Ok(Self {
            client: Arc::new(client),
            owner: owner.to_string(),
            repo: repo.to_string(),
            config,
        })
    }

    /// Builds the base HTTP client with JWT authentication header, using the
    /// API base URL from the subsystem configuration.
    fn build_base_client(api_base_url: &str, jwt_token: &str) -> Result<Octocrab> {
        let client = Octocrab::builder()
            .base_uri(api_base_url)
            .map_err(|e| GitHubError::Auth(format!("Failed to set base URI: {}", e)))?
            .add_header(
                HeaderName::from_static("authorization"),
                format!("Bearer {}", jwt_token),
            )
            .build()
            .map_err(|e| GitHubError::Auth(format!("Failed to build client: {}", e)))?;

        Ok(client)
    }

    /// Exchanges the JWT for an installation access token by calling the GitHub
    /// App installations endpoint.
    async fn get_installation_token(
        base_client: &Octocrab,
        installation_id: u64,
    ) -> Result<String> {
        let url = format!("/app/installations/{}/access_tokens", installation_id);
        let token_response = base_client
            ._get(&url)
            .await
            .map_err(|e| GitHubError::Auth(format!("Failed to get installation token: {}", e)))?;

        let body_bytes = BodyExt::collect(token_response.into_body())
            .await
            .map_err(|e| GitHubError::Auth(format!("Failed to collect response body: {}", e)))?
            .to_bytes();

        let token_json: serde_json::Value = serde_json::from_slice(&body_bytes)
            .map_err(|e| GitHubError::Auth(format!("Failed to parse token response: {}", e)))?;

        token_json["token"]
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| GitHubError::Auth("No token in response".to_string()).into())
    }

    /// Builds the authenticated client using the installation token and the API
    /// base URL from the subsystem configuration.
    fn build_authenticated_client(api_base_url: &str, token: &str) -> Result<Octocrab> {
        let client = Octocrab::builder()
            .base_uri(api_base_url)
            .map_err(|e| GitHubError::Auth(format!("Failed to set base URI: {}", e)))?
            .personal_token(token.to_string())
            .build()
            .map_err(|e| GitHubError::Auth(format!("Failed to build client: {}", e)))?;

        Ok(client)
    }

    /// Generates a JWT token for GitHub App authentication using the configured
    /// lifetime from the subsystem configuration.
    ///
    /// The JWT is signed with the GitHub App's private key and contains the
    /// app ID as the issuer, the current timestamp as the issued-at time,
    /// and an expiration time based on the configured lifetime.
    fn generate_jwt_with_lifetime(
        app_id: u64,
        private_key: &str,
        lifetime_secs: u64,
    ) -> irvin_core::Result<String> {
        let now = Utc::now();
        let claims = Claims {
            iss: app_id.to_string(),
            iat: now.timestamp(),
            exp: (now + Duration::from_secs(lifetime_secs)).timestamp(),
        };

        let header = Header::new(Algorithm::RS256);
        let encoding_key = EncodingKey::from_rsa_pem(private_key.as_bytes())
            .map_err(|e| GitHubError::Auth(format!("Invalid private key: {}", e)))?;

        encode(&header, &claims, &encoding_key)
            .map_err(|e| GitHubError::Auth(format!("Failed to encode JWT: {}", e)))
            .map_err(IrvinError::from)
    }

    /// Creates a GitHub client from credentials stored in the OS keychain,
    /// using the default subsystem configuration for key names.
    ///
    /// This is the recommended way to create a client for interactive use.
    /// Credentials should be stored using `irvin github login` or the
    /// `save_app_credentials` method.
    pub async fn from_keychain() -> Result<Self> {
        Self::from_keychain_with_owner_repo(None, None).await
    }

    /// Creates a GitHub client from keychain with optional owner/repo overrides,
    /// using the default subsystem configuration.
    ///
    /// If owner and repo are not provided, they will be retrieved from the
    /// keychain using the configured key names. If they are not stored there
    /// either, an error is returned.
    pub async fn from_keychain_with_owner_repo(
        owner: Option<&str>,
        repo: Option<&str>,
    ) -> Result<Self> {
        Self::from_keychain_with_config(owner, repo, GitHubSubsystemConfig::default()).await
    }

    /// Creates a GitHub client from keychain with a custom subsystem configuration.
    ///
    /// This method allows full customization of the secret key names used to
    /// retrieve credentials from the OS keychain, enabling multi-tenant or
    /// environment-specific configurations.
    pub async fn from_keychain_with_config(
        owner: Option<&str>,
        repo: Option<&str>,
        config: GitHubSubsystemConfig,
    ) -> Result<Self> {
        let secrets = SecretsManager::new(&config.service_name);

        let app_id = Self::get_required_secret(&secrets, &config.app_id_key, "App ID")?;
        let installation_id =
            Self::get_required_secret(&secrets, &config.installation_id_key, "Installation ID")?;
        let private_key =
            Self::get_required_secret(&secrets, &config.private_key_key, "Private Key")?;

        let stored_owner = secrets.get(&config.owner_key).ok().flatten();
        let stored_repo = secrets.get(&config.repo_key).ok().flatten();

        let final_owner = owner.or(stored_owner.as_deref()).ok_or_else(|| {
            GitHubError::Config(
                "No repository configured. Run 'irvin github login' and set a default repo, or pass owner/repo explicitly.".to_string(),
            )
        })?;
        let final_repo = repo.or(stored_repo.as_deref()).ok_or_else(|| {
            GitHubError::Config(
                "No repository configured. Run 'irvin github login' and set a default repo."
                    .to_string(),
            )
        })?;

        Self::with_config(&app_id, &installation_id, &private_key, final_owner, final_repo, config).await
    }

    /// Retrieves a required secret from the keychain, returning an error if not found.
    fn get_required_secret(
        secrets: &SecretsManager,
        key: &str,
        name: &str,
    ) -> Result<String> {
        secrets
            .get(key)
            .map_err(|e| {
                IrvinError::from(GitHubError::Auth(format!(
                    "Failed to retrieve {}: {}",
                    name, e
                )))
            })?
            .ok_or_else(|| {
                GitHubError::Auth(format!(
                    "GitHub {} not found. Run `irvin github login` to authenticate.",
                    name
                ))
                .into()
            })
    }

    /// Stores GitHub App credentials in the OS keychain using the default
    /// subsystem configuration for key names.
    ///
    /// These credentials are used for all subsequent GitHub API operations.
    /// The private key is stored securely and never logged or exposed.
    pub fn save_app_credentials(
        app_id: &str,
        installation_id: &str,
        private_key: &str,
    ) -> Result<()> {
        Self::save_app_credentials_with_config(
            app_id,
            installation_id,
            private_key,
            GitHubSubsystemConfig::default(),
        )
    }

    /// Stores GitHub App credentials in the OS keychain using a custom
    /// subsystem configuration for key names.
    ///
    /// This method allows multi-tenant or environment-specific credential
    /// storage by using different key names from the configuration.
    pub fn save_app_credentials_with_config(
        app_id: &str,
        installation_id: &str,
        private_key: &str,
        config: GitHubSubsystemConfig,
    ) -> Result<()> {
        let secrets = SecretsManager::new(&config.service_name);
        Self::store_secret(&secrets, &config.app_id_key, app_id, "App ID")?;
        Self::store_secret(
            &secrets,
            &config.installation_id_key,
            installation_id,
            "Installation ID",
        )?;
        Self::store_secret(&secrets, &config.private_key_key, private_key, "Private Key")?;

        info!("GitHub App credentials saved securely to OS Keychain");
        Ok(())
    }

    /// Stores a single secret in the keychain with error handling.
    fn store_secret(
        secrets: &SecretsManager,
        key: &str,
        value: &str,
        name: &str,
    ) -> Result<()> {
        secrets
            .store(key, value)
            .map_err(|e| IrvinError::from(GitHubError::Auth(format!("Failed to store {}: {}", name, e))))
    }

    /// Stores optional owner/repo for default repository targeting using the
    /// default subsystem configuration.
    pub fn save_default_repo(owner: &str, repo: &str) -> Result<()> {
        Self::save_default_repo_with_config(owner, repo, GitHubSubsystemConfig::default())
    }

    /// Stores optional owner/repo for default repository targeting using a
    /// custom subsystem configuration.
    pub fn save_default_repo_with_config(
        owner: &str,
        repo: &str,
        config: GitHubSubsystemConfig,
    ) -> Result<()> {
        let secrets = SecretsManager::new(&config.service_name);
        Self::store_secret(&secrets, &config.owner_key, owner, "owner")?;
        Self::store_secret(&secrets, &config.repo_key, repo, "repo")?;

        info!("Default repository saved: {}/{}", owner, repo);
        Ok(())
    }

    /// Checks if all required GitHub App credentials exist in the OS keychain
    /// using the default subsystem configuration.
    ///
    /// Returns true only if the app ID, installation ID, and private key
    /// are all present. This does not validate the credentials, only checks
    /// for their existence.
    pub fn is_authenticated() -> bool {
        Self::is_authenticated_with_config(GitHubSubsystemConfig::default())
    }

    /// Checks if all required GitHub App credentials exist in the OS keychain
    /// using a custom subsystem configuration.
    pub fn is_authenticated_with_config(config: GitHubSubsystemConfig) -> bool {
        let secrets = SecretsManager::new(&config.service_name);
        secrets.exists(&config.app_id_key)
            && secrets.exists(&config.installation_id_key)
            && secrets.exists(&config.private_key_key)
    }

    /// Deletes all GitHub App credentials from the OS keychain using the
    /// default subsystem configuration.
    ///
    /// This removes the app ID, installation ID, private key, and any
    /// stored default repository information. After calling this method,
    /// `is_authenticated` will return false.
    pub fn delete_credentials() -> Result<()> {
        Self::delete_credentials_with_config(GitHubSubsystemConfig::default())
    }

    /// Deletes all GitHub App credentials from the OS keychain using a
    /// custom subsystem configuration.
    pub fn delete_credentials_with_config(config: GitHubSubsystemConfig) -> Result<()> {
        let secrets = SecretsManager::new(&config.service_name);
        Self::delete_secret(&secrets, &config.app_id_key, "App ID")?;
        Self::delete_secret(&secrets, &config.installation_id_key, "Installation ID")?;
        Self::delete_secret(&secrets, &config.private_key_key, "Private Key")?;
        Self::delete_secret(&secrets, &config.owner_key, "owner")?;
        Self::delete_secret(&secrets, &config.repo_key, "repo")?;

        info!("GitHub App credentials removed from OS Keychain");
        Ok(())
    }

    /// Deletes a single secret from the keychain with error handling.
    fn delete_secret(secrets: &SecretsManager, key: &str, name: &str) -> Result<()> {
        secrets
            .delete(key)
            .map_err(|e| IrvinError::from(GitHubError::Auth(format!("Failed to delete {}: {}", name, e))))
    }

    /// Creates a new pull request with the specified title, body, head branch,
    /// and base branch.
    ///
    /// If draft is true, the PR is created as a draft. Returns the created
    /// pull request with all metadata populated from the GitHub API response.
    pub async fn create_pull_request(&self, pr: CreatePullRequest) -> Result<PullRequest> {
        debug!(
            "Creating PR: {} -> {} (draft: {})",
            pr.head, pr.base, pr.draft
        );

        let pulls = self.client.pulls(&self.owner, &self.repo);
        let created = pulls
            .create(pr.title.clone(), pr.head.clone(), pr.base.clone())
            .body(pr.body.clone())
            .draft(pr.draft)
            .send()
            .await
            .map_err(|e| GitHubError::Api(format!("Failed to create PR: {}", e)))?;

        let result = Self::convert_pr_response(&created);
        info!("Created PR #{}: {}", result.number, result.title);
        Ok(result)
    }

    /// Lists pull requests with optional state filter.
    ///
    /// If state is None, all pull requests are returned. Otherwise, only
    /// pull requests matching the specified state are returned. Note that
    /// merged PRs are returned with state Merged, not Closed.
    pub async fn list_pull_requests(
        &self,
        state: Option<PullRequestState>,
    ) -> Result<Vec<PullRequest>> {
        debug!("Listing PRs for {}/{}", self.owner, self.repo);

        let pulls = self.client.pulls(&self.owner, &self.repo);
        let mut builder = pulls.list();

        if let Some(state) = state {
            builder = builder.state(match state {
                PullRequestState::Open => octocrab::params::State::Open,
                PullRequestState::Closed | PullRequestState::Merged => {
                    octocrab::params::State::Closed
                }
            });
        }

        let page = builder
            .send()
            .await
            .map_err(|e| GitHubError::Api(format!("Failed to list PRs: {}", e)))?;

        let prs: Vec<PullRequest> = page.items.iter().map(Self::convert_pr_response).collect();

        info!("Listed {} PRs", prs.len());
        Ok(prs)
    }

    /// Gets the diff for a pull request as a unified diff string.
    pub async fn get_pull_request_diff(&self, number: u64) -> Result<String> {
        debug!("Getting diff for PR #{}", number);

        let pulls = self.client.pulls(&self.owner, &self.repo);
        let diff = pulls
            .get_diff(number)
            .await
            .map_err(|e| GitHubError::Api(format!("Failed to get PR diff: {}", e)))?;

        Ok(diff)
    }

    /// Posts a comment on a pull request as the authenticated GitHub App.
    ///
    /// Returns the created comment with its ID and timestamp.
    pub async fn post_comment(&self, number: u64, body: &str) -> Result<PullRequestComment> {
        debug!("Posting comment to PR #{}", number);

        let issues = self.client.issues(&self.owner, &self.repo);
        let comment = issues
            .create_comment(number, body)
            .await
            .map_err(|e| GitHubError::Api(format!("Failed to post comment: {}", e)))?;

        let pr_comment = PullRequestComment {
            id: comment.id.into_inner(),
            body: comment.body.unwrap_or_default(),
            author: comment.user.login.clone(),
            created_at: comment.created_at,
        };

        info!("Posted comment #{} to PR #{}", pr_comment.id, number);
        Ok(pr_comment)
    }

    /// Gets check suites for a specific commit SHA.
    ///
    /// Returns all check suites associated with the given SHA, including
    /// their status and conclusion (if completed).
    pub async fn get_check_suites(&self, sha: &str) -> Result<Vec<CheckSuite>> {
        debug!("Getting check suites for SHA {}", sha);

        let checks = self.client.checks(&self.owner, &self.repo);
        let suites = checks
            .list_check_suites_for_git_ref(octocrab::params::repos::Commitish(sha.to_string()))
            .send()
            .await
            .map_err(|e| GitHubError::Api(format!("Failed to get check suites: {}", e)))?;

        let check_suites: Vec<CheckSuite> = suites.check_suites.into_iter().map(Self::convert_check_suite).collect();

        info!("Retrieved {} check suites", check_suites.len());
        Ok(check_suites)
    }

    /// Converts an octocrab check suite to our internal representation.
    fn convert_check_suite(suite: octocrab::models::checks::CheckSuite) -> CheckSuite {
        let status = match format!("{:?}", suite.status).to_lowercase().as_str() {
            s if s.contains("queued") => CheckStatus::Queued,
            s if s.contains("progress") => CheckStatus::InProgress,
            s if s.contains("completed") => CheckStatus::Completed,
            _ => CheckStatus::Queued,
        };

        let conclusion = suite.conclusion.map(|c| {
            let c_str = format!("{:?}", c).to_lowercase();
            match c_str.as_str() {
                s if s.contains("success") => CheckConclusion::Success,
                s if s.contains("failure") => CheckConclusion::Failure,
                s if s.contains("neutral") => CheckConclusion::Neutral,
                s if s.contains("cancelled") => CheckConclusion::Cancelled,
                s if s.contains("timed") => CheckConclusion::TimedOut,
                s if s.contains("action") => CheckConclusion::ActionRequired,
                _ => CheckConclusion::Neutral,
            }
        });

        CheckSuite {
            id: suite.id.into_inner(),
            status,
            conclusion,
            head_sha: suite.head_sha.clone(),
        }
    }

    /// Gets a specific pull request by number.
    pub async fn get_pull_request(&self, number: u64) -> Result<PullRequest> {
        let pulls = self.client.pulls(&self.owner, &self.repo);
        let pr = pulls
            .get(number)
            .await
            .map_err(|e| GitHubError::Api(format!("Failed to get PR #{}: {}", number, e)))?;

        Ok(Self::convert_pr_response(&pr))
    }

    /// Merges a pull request using the specified merge method.
    ///
    /// The merge method can be Merge, Squash, or Rebase. Returns whether
    /// the merge was successful and any message from the API.
    pub async fn merge_pull_request(
        &self,
        number: u64,
        merge_method: MergeMethod,
    ) -> Result<MergeResult> {
        let pulls = self.client.pulls(&self.owner, &self.repo);
        let result = pulls
            .merge(number)
            .method(merge_method)
            .send()
            .await
            .map_err(|e| GitHubError::Api(format!("Failed to merge PR #{}: {}", number, e)))?;

        Ok(MergeResult {
            merged: result.merged,
            message: result.message.unwrap_or_default(),
        })
    }

    /// Converts an octocrab pull request response to our internal representation.
    fn convert_pr_response<T>(pr: &T) -> PullRequest
    where
        T: std::borrow::Borrow<octocrab::models::pulls::PullRequest>,
    {
        let pr = pr.borrow();
        PullRequest {
            number: pr.number,
            title: pr.title.clone().unwrap_or_default(),
            body: pr.body.clone(),
            state: Self::determine_pr_state(pr),
            html_url: pr.html_url.as_ref().map(|u| u.to_string()).unwrap_or_default(),
            created_at: pr.created_at.unwrap_or_else(Utc::now),
            updated_at: pr.updated_at.unwrap_or_else(Utc::now),
            head_branch: pr.head.ref_field.clone(),
            base_branch: pr.base.ref_field.clone(),
            author: pr
                .user
                .as_ref()
                .map(|u| u.login.clone())
                .unwrap_or_else(|| "unknown".to_string()),
        }
    }

    /// Determines the state of a pull request, distinguishing between merged and closed.
    fn determine_pr_state(pr: &octocrab::models::pulls::PullRequest) -> PullRequestState {
        match pr.state {
            Some(octocrab::models::IssueState::Open) => PullRequestState::Open,
            Some(octocrab::models::IssueState::Closed) => {
                if pr.merged_at.is_some() {
                    PullRequestState::Merged
                } else {
                    PullRequestState::Closed
                }
            }
            _ => PullRequestState::Closed,
        }
    }

    /// Returns a reference to the subsystem configuration used by this client.
    #[must_use]
    pub fn config(&self) -> &GitHubSubsystemConfig {
        &self.config
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{MergeMethod, MergeResult, PullRequestState};
    use irvin_core::IrvinError;

    #[test]
    fn generate_jwt_with_invalid_key_returns_error() {
        let result = GitHubClient::generate_jwt_with_lifetime(
            12345,
            "not-a-valid-key",
            600,
        );
        assert!(result.is_err());
    }

    #[test]
    fn generate_jwt_with_empty_key_returns_error() {
        let result = GitHubClient::generate_jwt_with_lifetime(12345, "", 600);
        assert!(result.is_err());
    }

    #[test]
    fn generate_jwt_with_real_rsa_key_succeeds() {
        let key = generate_real_rsa_key();
        if key.is_empty() {
            return;
        }
        let result = GitHubClient::generate_jwt_with_lifetime(12345, &key, 600);
        assert!(result.is_ok());
        let token = result.unwrap();
        assert!(!token.is_empty());
        let parts: Vec<&str> = token.split('.').collect();
        assert_eq!(parts.len(), 3, "JWT must have 3 dot-separated parts");
    }

    #[test]
    fn generate_jwt_with_zero_lifetime_succeeds() {
        let key = generate_real_rsa_key();
        if key.is_empty() {
            return;
        }
        let result = GitHubClient::generate_jwt_with_lifetime(99999, &key, 0);
        assert!(result.is_ok());
    }

    #[test]
    fn generate_jwt_with_large_app_id() {
        let key = generate_real_rsa_key();
        if key.is_empty() {
            return;
        }
        let result = GitHubClient::generate_jwt_with_lifetime(u64::MAX, &key, 600);
        assert!(result.is_ok());
    }

    #[test]
    fn generate_jwt_tokens_differ_for_different_app_ids() {
        let key = generate_real_rsa_key();
        if key.is_empty() {
            return;
        }
        let token_a = GitHubClient::generate_jwt_with_lifetime(111, &key, 600).unwrap();
        let token_b = GitHubClient::generate_jwt_with_lifetime(222, &key, 600).unwrap();
        assert_ne!(token_a, token_b);
    }

    fn generate_real_rsa_key() -> String {
        let output = std::process::Command::new("openssl")
            .args(["genrsa", "2048"])
            .output();
        match output {
            Ok(out) if out.status.success() => {
                String::from_utf8_lossy(&out.stdout).to_string()
            }
            _ => String::new(),
        }
    }

    #[ignore = "requires OS keyring daemon"]
    #[test]
    fn save_and_check_credentials_with_config() {
        let config = irvin_config::GitHubSubsystemConfig {
            service_name: format!("irvin_test_{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        let result = GitHubClient::save_app_credentials_with_config(
            "12345",
            "67890",
            "fake-private-key",
            config.clone(),
        );
        assert!(result.is_ok());
        let is_auth = GitHubClient::is_authenticated_with_config(config.clone());
        assert!(is_auth);
        let result = GitHubClient::delete_credentials_with_config(config.clone());
        assert!(result.is_ok());
        let is_auth_after = GitHubClient::is_authenticated_with_config(config);
        assert!(!is_auth_after);
    }

    #[test]
    fn is_authenticated_returns_false_without_credentials() {
        let config = irvin_config::GitHubSubsystemConfig {
            service_name: format!("irvin_test_empty_{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        assert!(!GitHubClient::is_authenticated_with_config(config));
    }

    #[ignore = "requires OS keyring daemon"]
    #[test]
    fn save_default_repo_with_config() {
        let config = irvin_config::GitHubSubsystemConfig {
            service_name: format!("irvin_test_repo_{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        let result = GitHubClient::save_default_repo_with_config(
            "testowner",
            "testrepo",
            config.clone(),
        );
        assert!(result.is_ok());
        let _ = GitHubClient::delete_credentials_with_config(config);
    }

    #[test]
    fn delete_credentials_when_none_exist() {
        let config = irvin_config::GitHubSubsystemConfig {
            service_name: format!("irvin_test_del_{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        let result = GitHubClient::delete_credentials_with_config(config);
        assert!(result.is_ok());
    }

    #[test]
    fn get_required_secret_returns_error_for_missing() {
        let config = irvin_config::GitHubSubsystemConfig {
            service_name: format!("irvin_test_missing_{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        let secrets = irvin_config::SecretsManager::new(&config.service_name);
        let result = GitHubClient::get_required_secret(
            &secrets,
            "nonexistent_key_xyz",
            "Test Secret",
        );
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn new_with_invalid_app_id_fails() {
        let result = GitHubClient::new(
            "not_a_number",
            "12345",
            "fake-key",
            "owner",
            "repo",
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn new_with_invalid_installation_id_fails() {
        let result = GitHubClient::new(
            "12345",
            "not_a_number",
            "fake-key",
            "owner",
            "repo",
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn new_with_invalid_private_key_fails() {
        let result = GitHubClient::new(
            "12345",
            "67890",
            "invalid-key-content",
            "owner",
            "repo",
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn with_config_invalid_app_id_fails() {
        let result = GitHubClient::with_config(
            "abc",
            "12345",
            "fake-key",
            "owner",
            "repo",
            irvin_config::GitHubSubsystemConfig::default(),
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn with_config_invalid_installation_id_fails() {
        let result = GitHubClient::with_config(
            "12345",
            "xyz",
            "fake-key",
            "owner",
            "repo",
            irvin_config::GitHubSubsystemConfig::default(),
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn from_keychain_fails_without_credentials() {
        let result = GitHubClient::from_keychain().await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn from_keychain_with_owner_repo_fails_without_credentials() {
        let result = GitHubClient::from_keychain_with_owner_repo(
            Some("owner"),
            Some("repo"),
        )
        .await;
        assert!(result.is_err());
    }

    #[test]
    fn pull_request_state_variants_are_distinct() {
        assert_ne!(PullRequestState::Open, PullRequestState::Closed);
        assert_ne!(PullRequestState::Open, PullRequestState::Merged);
        assert_ne!(PullRequestState::Closed, PullRequestState::Merged);
    }

    #[test]
    fn pull_request_state_display_is_stable() {
        assert_eq!(PullRequestState::Open.to_string(), "open");
        assert_eq!(PullRequestState::Closed.to_string(), "closed");
        assert_eq!(PullRequestState::Merged.to_string(), "merged");
    }

    #[test]
    fn pull_request_state_copy_semantics() {
        let a = PullRequestState::Open;
        let b = a;
        assert_eq!(a, b);
        let cloned = a.clone();
        assert_eq!(a, cloned);
    }

    #[test]
    fn pull_request_state_serde_round_trip() {
        let states = [
            PullRequestState::Open,
            PullRequestState::Closed,
            PullRequestState::Merged,
        ];
        for state in &states {
            let json = serde_json::to_string(state).expect("serialize");
            let decoded: PullRequestState =
                serde_json::from_str(&json).expect("deserialize");
            assert_eq!(*state, decoded);
        }
    }

    #[test]
    fn pull_request_state_deserializes_from_lowercase() {
        let open: PullRequestState =
            serde_json::from_str(r#""open""#).expect("deserialize open");
        assert_eq!(open, PullRequestState::Open);

        let closed: PullRequestState =
            serde_json::from_str(r#""closed""#).expect("deserialize closed");
        assert_eq!(closed, PullRequestState::Closed);

        let merged: PullRequestState =
            serde_json::from_str(r#""merged""#).expect("deserialize merged");
        assert_eq!(merged, PullRequestState::Merged);
    }

    #[test]
    fn merge_method_display_is_stable() {
        assert_eq!(MergeMethod::Merge.to_string(), "merge");
        assert_eq!(MergeMethod::Squash.to_string(), "squash");
        assert_eq!(MergeMethod::Rebase.to_string(), "rebase");
    }

    #[test]
    fn merge_method_serde_round_trip() {
        let methods = [
            MergeMethod::Merge,
            MergeMethod::Squash,
            MergeMethod::Rebase,
        ];
        for method in &methods {
            let json = serde_json::to_string(method).expect("serialize");
            let decoded: MergeMethod =
                serde_json::from_str(&json).expect("deserialize");
            assert_eq!(*method, decoded);
        }
    }

    #[test]
    fn merge_method_converts_to_octocrab_parameter() {
        assert_eq!(
            octocrab::params::pulls::MergeMethod::from(MergeMethod::Merge),
            octocrab::params::pulls::MergeMethod::Merge
        );
        assert_eq!(
            octocrab::params::pulls::MergeMethod::from(MergeMethod::Squash),
            octocrab::params::pulls::MergeMethod::Squash
        );
        assert_eq!(
            octocrab::params::pulls::MergeMethod::from(MergeMethod::Rebase),
            octocrab::params::pulls::MergeMethod::Rebase
        );
    }

    #[test]
    fn merge_method_copy_semantics() {
        let original = MergeMethod::Squash;
        let copied = original;
        assert_eq!(original, copied);
    }

    #[test]
    fn merge_result_serialization() {
        let result = MergeResult {
            merged: true,
            message: "Pull request successfully merged.".to_string(),
        };
        let json = serde_json::to_string(&result).expect("serialize");
        assert!(json.contains("\"merged\":true"));
        assert!(json.contains("successfully merged"));
    }

    #[test]
    fn merge_result_deserialization() {
        let json = r#"{"merged":false,"message":"Conflict detected"}"#;
        let result: MergeResult =
            serde_json::from_str(json).expect("deserialize");
        assert!(!result.merged);
        assert_eq!(result.message, "Conflict detected");
    }

    #[test]
    fn merge_result_round_trip() {
        let original = MergeResult {
            merged: true,
            message: "Merged via squash".to_string(),
        };
        let json = serde_json::to_string(&original).expect("serialize");
        let decoded: MergeResult =
            serde_json::from_str(&json).expect("deserialize");
        assert_eq!(original.merged, decoded.merged);
        assert_eq!(original.message, decoded.message);
    }

    #[test]
    fn check_status_display_is_stable() {
        assert_eq!(CheckStatus::Queued.to_string(), "queued");
        assert_eq!(CheckStatus::InProgress.to_string(), "in_progress");
        assert_eq!(CheckStatus::Completed.to_string(), "completed");
    }

    #[test]
    fn check_status_serde_round_trip() {
        let statuses = [
            CheckStatus::Queued,
            CheckStatus::InProgress,
            CheckStatus::Completed,
        ];
        for status in &statuses {
            let json = serde_json::to_string(status).expect("serialize");
            let decoded: CheckStatus =
                serde_json::from_str(&json).expect("deserialize");
            assert_eq!(*status, decoded);
        }
    }

    #[test]
    fn check_conclusion_display_is_stable() {
        assert_eq!(CheckConclusion::Success.to_string(), "success");
        assert_eq!(CheckConclusion::Failure.to_string(), "failure");
        assert_eq!(CheckConclusion::Neutral.to_string(), "neutral");
        assert_eq!(CheckConclusion::Cancelled.to_string(), "cancelled");
        assert_eq!(CheckConclusion::TimedOut.to_string(), "timed_out");
        assert_eq!(
            CheckConclusion::ActionRequired.to_string(),
            "action_required"
        );
    }

    #[test]
    fn check_conclusion_serde_round_trip() {
        let conclusions = [
            CheckConclusion::Success,
            CheckConclusion::Failure,
            CheckConclusion::Neutral,
            CheckConclusion::Cancelled,
            CheckConclusion::TimedOut,
            CheckConclusion::ActionRequired,
        ];
        for conclusion in &conclusions {
            let json = serde_json::to_string(conclusion).expect("serialize");
            let decoded: CheckConclusion =
                serde_json::from_str(&json).expect("deserialize");
            assert_eq!(*conclusion, decoded);
        }
    }

    #[test]
    fn check_conclusion_deserializes_from_snake_case() {
        let success: CheckConclusion =
            serde_json::from_str(r#""success""#).expect("deserialize");
        assert_eq!(success, CheckConclusion::Success);

        let timed_out: CheckConclusion =
            serde_json::from_str(r#""timed_out""#).expect("deserialize");
        assert_eq!(timed_out, CheckConclusion::TimedOut);

        let action_required: CheckConclusion =
            serde_json::from_str(r#""action_required""#).expect("deserialize");
        assert_eq!(action_required, CheckConclusion::ActionRequired);
    }

    #[test]
    fn check_suite_struct_fields() {
        let suite = CheckSuite {
            id: 42,
            status: CheckStatus::Completed,
            conclusion: Some(CheckConclusion::Success),
            head_sha: "abc123".to_string(),
        };
        assert_eq!(suite.id, 42);
        assert_eq!(suite.status, CheckStatus::Completed);
        assert_eq!(suite.conclusion, Some(CheckConclusion::Success));
        assert_eq!(suite.head_sha, "abc123");
    }

    #[test]
    fn check_suite_with_no_conclusion() {
        let suite = CheckSuite {
            id: 99,
            status: CheckStatus::InProgress,
            conclusion: None,
            head_sha: "deadbeef".to_string(),
        };
        assert_eq!(suite.status, CheckStatus::InProgress);
        assert!(suite.conclusion.is_none());
    }

    #[test]
    fn check_suite_serde_round_trip() {
        let original = CheckSuite {
            id: 7,
            status: CheckStatus::Completed,
            conclusion: Some(CheckConclusion::Failure),
            head_sha: "sha256hash".to_string(),
        };
        let json = serde_json::to_string(&original).expect("serialize");
        let decoded: CheckSuite =
            serde_json::from_str(&json).expect("deserialize");
        assert_eq!(original.id, decoded.id);
        assert_eq!(original.status, decoded.status);
        assert_eq!(original.conclusion, decoded.conclusion);
        assert_eq!(original.head_sha, decoded.head_sha);
    }

    #[test]
    fn create_pull_request_struct_fields() {
        let pr = CreatePullRequest {
            title: "Add feature X".to_string(),
            body: "Detailed description".to_string(),
            head: "feature-branch".to_string(),
            base: "main".to_string(),
            draft: true,
        };
        assert_eq!(pr.title, "Add feature X");
        assert_eq!(pr.body, "Detailed description");
        assert_eq!(pr.head, "feature-branch");
        assert_eq!(pr.base, "main");
        assert!(pr.draft);
    }

    #[test]
    fn create_pull_request_non_draft() {
        let pr = CreatePullRequest {
            title: "Fix bug".to_string(),
            body: "Fixes the issue".to_string(),
            head: "fix-bug".to_string(),
            base: "develop".to_string(),
            draft: false,
        };
        assert!(!pr.draft);
    }

    #[test]
    fn pull_request_comment_struct_fields() {
        let comment = PullRequestComment {
            id: 1,
            body: "Looks good!".to_string(),
            author: "reviewer".to_string(),
            created_at: chrono::Utc::now(),
        };
        assert_eq!(comment.id, 1);
        assert_eq!(comment.body, "Looks good!");
        assert_eq!(comment.author, "reviewer");
    }

    #[test]
    fn pull_request_comment_serde_round_trip() {
        let now = chrono::Utc::now();
        let original = PullRequestComment {
            id: 42,
            body: "Test comment".to_string(),
            author: "bot".to_string(),
            created_at: now,
        };
        let json = serde_json::to_string(&original).expect("serialize");
        let decoded: PullRequestComment =
            serde_json::from_str(&json).expect("deserialize");
        assert_eq!(original.id, decoded.id);
        assert_eq!(original.body, decoded.body);
        assert_eq!(original.author, decoded.author);
    }

    #[test]
    fn pull_request_struct_construction() {
        let now = chrono::Utc::now();
        let pr = PullRequest {
            number: 42,
            title: "Test PR".to_string(),
            body: Some("Description".to_string()),
            state: PullRequestState::Open,
            html_url: "https://github.com/o/r/pull/42".to_string(),
            created_at: now,
            updated_at: now,
            head_branch: "feature".to_string(),
            base_branch: "main".to_string(),
            author: "dev".to_string(),
        };
        assert_eq!(pr.number, 42);
        assert_eq!(pr.title, "Test PR");
        assert_eq!(pr.body, Some("Description".to_string()));
        assert_eq!(pr.state, PullRequestState::Open);
        assert_eq!(pr.head_branch, "feature");
        assert_eq!(pr.base_branch, "main");
        assert_eq!(pr.author, "dev");
    }

    #[test]
    fn pull_request_with_null_body() {
        let now = chrono::Utc::now();
        let pr = PullRequest {
            number: 1,
            title: "No body".to_string(),
            body: None,
            state: PullRequestState::Merged,
            html_url: "https://github.com/o/r/pull/1".to_string(),
            created_at: now,
            updated_at: now,
            head_branch: "fix".to_string(),
            base_branch: "main".to_string(),
            author: "unknown".to_string(),
        };
        assert!(pr.body.is_none());
        assert_eq!(pr.state, PullRequestState::Merged);
    }

    #[test]
    fn pull_request_serde_round_trip() {
        let now = chrono::Utc::now();
        let original = PullRequest {
            number: 10,
            title: "Round trip".to_string(),
            body: Some("test".to_string()),
            state: PullRequestState::Closed,
            html_url: "https://github.com/o/r/pull/10".to_string(),
            created_at: now,
            updated_at: now,
            head_branch: "branch-a".to_string(),
            base_branch: "main".to_string(),
            author: "alice".to_string(),
        };
        let json = serde_json::to_string(&original).expect("serialize");
        let decoded: PullRequest =
            serde_json::from_str(&json).expect("deserialize");
        assert_eq!(original.number, decoded.number);
        assert_eq!(original.title, decoded.title);
        assert_eq!(original.state, decoded.state);
        assert_eq!(original.head_branch, decoded.head_branch);
        assert_eq!(original.author, decoded.author);
    }

    #[test]
    fn github_error_display_messages() {
        assert_eq!(
            GitHubError::Api("fail".into()).to_string(),
            "GitHub API error: fail"
        );
        assert_eq!(
            GitHubError::Auth("bad token".into()).to_string(),
            "Authentication failed: bad token"
        );
        assert_eq!(
            GitHubError::RateLimit(60).to_string(),
            "Rate limit exceeded: retry after 60 seconds"
        );
        assert_eq!(
            GitHubError::RepoNotFound("o".into(), "r".into()).to_string(),
            "Repository not found: o/r"
        );
        assert_eq!(
            GitHubError::PullRequestNotFound(42).to_string(),
            "Pull request not found: #42"
        );
        assert_eq!(
            GitHubError::AccessDenied("nope".into()).to_string(),
            "Access denied: nope"
        );
        assert_eq!(
            GitHubError::InvalidSignature.to_string(),
            "Webhook signature verification failed"
        );
        assert_eq!(
            GitHubError::Network("timeout".into()).to_string(),
            "Network error: timeout"
        );
        assert_eq!(
            GitHubError::Config("missing".into()).to_string(),
            "Configuration error: missing"
        );
    }

    #[test]
    fn github_error_from_octocrab_all_status_codes() {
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

        let err = GitHubError::from_octocrab_error("bad gateway", Some(502));
        assert!(matches!(err, GitHubError::Api(_)));

        let err = GitHubError::from_octocrab_error("no content", Some(204));
        assert!(matches!(err, GitHubError::Api(_)));
    }

    #[test]
    fn github_error_to_irvin_error_all_variants() {
        let irvin: IrvinError = GitHubError::Api("test".into()).into();
        assert!(matches!(irvin, IrvinError::Network { .. }));

        let irvin: IrvinError = GitHubError::Auth("bad".into()).into();
        assert!(matches!(irvin, IrvinError::Config { .. }));

        let irvin: IrvinError = GitHubError::RateLimit(30).into();
        assert!(matches!(irvin, IrvinError::Network { .. }));

        let irvin: IrvinError =
            GitHubError::RepoNotFound("o".into(), "r".into()).into();
        assert!(matches!(irvin, IrvinError::Config { .. }));

        let irvin: IrvinError = GitHubError::PullRequestNotFound(1).into();
        assert!(matches!(irvin, IrvinError::Config { .. }));

        let irvin: IrvinError = GitHubError::AccessDenied("no".into()).into();
        assert!(matches!(irvin, IrvinError::Config { .. }));

        let irvin: IrvinError = GitHubError::InvalidSignature.into();
        assert!(matches!(irvin, IrvinError::Config { .. }));

        let io_err =
            std::io::Error::new(std::io::ErrorKind::NotFound, "gone");
        let irvin: IrvinError = GitHubError::Io(io_err).into();
        assert!(matches!(irvin, IrvinError::Storage { .. }));

        let irvin: IrvinError = GitHubError::Network("down".into()).into();
        assert!(matches!(irvin, IrvinError::Network { .. }));

        let irvin: IrvinError = GitHubError::Config("bad".into()).into();
        assert!(matches!(irvin, IrvinError::Config { .. }));
    }

    #[test]
    fn github_error_io_variant_from_std_io_error() {
        let io_err = std::io::Error::new(std::io::ErrorKind::BrokenPipe, "pipe");
        let gh_err: GitHubError = io_err.into();
        assert!(matches!(gh_err, GitHubError::Io(_)));
        assert!(gh_err.to_string().contains("pipe"));
    }

    #[test]
    fn github_subsystem_config_defaults() {
        let config = irvin_config::GitHubSubsystemConfig::default();
        assert_eq!(config.api_base_url, "https://api.github.com");
        assert_eq!(config.service_name, "irvin");
        assert_eq!(config.app_id_key, "github_app_id");
        assert_eq!(config.installation_id_key, "github_installation_id");
        assert_eq!(config.private_key_key, "github_private_key");
        assert_eq!(config.owner_key, "github_owner");
        assert_eq!(config.repo_key, "github_repo");
        assert_eq!(config.jwt_lifetime_secs, 600);
    }

    #[test]
    fn github_subsystem_config_custom_values() {
        let config = irvin_config::GitHubSubsystemConfig {
            api_base_url: "https://custom.api.github.com".to_string(),
            service_name: "test_svc".to_string(),
            jwt_lifetime_secs: 300,
            ..Default::default()
        };
        assert_eq!(config.api_base_url, "https://custom.api.github.com");
        assert_eq!(config.service_name, "test_svc");
        assert_eq!(config.jwt_lifetime_secs, 300);
    }
}
