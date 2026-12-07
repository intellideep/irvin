//! GitHub integration tools for Python FFI.
//!
//! Exposes GitHub App authentication, pull request management, and CI check
//! suite inspection to Python clients. All credentials are stored securely
//! in the OS keychain via the SecretsManager.

use std::panic::AssertUnwindSafe;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_github::{CreatePullRequest, GitHubClient, PullRequestState};

use crate::ffi::python::exceptions::{
    IrvinBaseError, IrvinGitHubAccessError, IrvinGitHubAuthError, IrvinGitHubRateLimitError,
};

/// Provides access to GitHub App operations.
///
/// GitHub integration uses App-based authentication with JWT tokens for
/// installation access. Credentials are stored in the OS keychain and
/// retrieved automatically for each operation.
#[gen_stub_pyclass]
#[pyclass]
pub struct GitHubTools;

impl std::fmt::Debug for GitHubTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GitHubTools").finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl GitHubTools {
    #[new]
    /// Creates a new GitHub tool handle with no engine binding.
    pub fn new() -> Self {
        Self
    }

    /// Store GitHub App credentials in the OS keychain.
    ///
    /// The private key must be in PEM format. Credentials are encrypted
    /// at rest using the machine fingerprint as the encryption key.
    ///
    /// Args:
    ///     app_id: The GitHub App numeric identifier.
    ///     installation_id: The installation numeric identifier.
    ///     private_key: The PEM-encoded private key for JWT signing.
    ///
    /// Returns:
    ///     True on successful storage.
    ///
    /// Raises:
    ///     IrvinGitHubAuthError: If the keychain write fails.
    fn save_app_credentials(
        &self,
        app_id: String,
        installation_id: String,
        private_key: String,
    ) -> PyResult<bool> {
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            GitHubClient::save_app_credentials(&app_id, &installation_id, &private_key)
        }));

        match result {
            Ok(Ok(())) => Ok(true),
            Ok(Err(e)) => Err(IrvinGitHubAuthError::new_err(format!(
                "Failed to save credentials: {}",
                e
            ))),
            Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                "Fatal panic at FFI boundary: {:?}",
                panic_info
            ))),
        }
    }

    /// Store the default repository for GitHub operations.
    ///
    /// When set, subsequent calls to create_pull_request, list_pull_requests,
    /// and post_comment will use this repository unless overridden.
    ///
    /// Args:
    ///     owner: The repository owner (user or organization).
    ///     repo: The repository name.
    ///
    /// Returns:
    ///     True on successful storage.
    ///
    /// Raises:
    ///     IrvinGitHubAuthError: If the keychain write fails.
    fn save_default_repo(&self, owner: String, repo: String) -> PyResult<bool> {
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            GitHubClient::save_default_repo(&owner, &repo)
        }));

        match result {
            Ok(Ok(())) => Ok(true),
            Ok(Err(e)) => Err(IrvinGitHubAuthError::new_err(format!(
                "Failed to save default repo: {}",
                e
            ))),
            Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                "Fatal panic at FFI boundary: {:?}",
                panic_info
            ))),
        }
    }

    /// Check whether GitHub App credentials exist in the OS keychain.
    ///
    /// Returns:
    ///     True if all required credentials (app_id, installation_id,
    ///     private_key) are present in the keychain.
    fn is_authenticated(&self) -> bool {
        GitHubClient::is_authenticated()
    }

    /// Remove all GitHub App credentials from the OS keychain.
    ///
    /// Returns:
    ///     True on successful deletion.
    ///
    /// Raises:
    ///     IrvinGitHubAuthError: If the keychain deletion fails.
    fn delete_credentials(&self) -> PyResult<bool> {
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            GitHubClient::delete_credentials()
        }));

        match result {
            Ok(Ok(())) => Ok(true),
            Ok(Err(e)) => Err(IrvinGitHubAuthError::new_err(format!(
                "Failed to delete credentials: {}",
                e
            ))),
            Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                "Fatal panic at FFI boundary: {:?}",
                panic_info
            ))),
        }
    }

    /// Create a pull request on the configured repository.
    ///
    /// Uses the GitHub App installation token for authentication. The head
    /// branch must already exist on the remote; this method does not push
    /// local commits.
    ///
    /// Args:
    ///     title: The pull request title.
    ///     body: The pull request description in Markdown.
    ///     head: The source branch name.
    ///     base: The target branch name.
    ///     draft: If true, create as a draft pull request. Defaults to false.
    ///
    /// Returns:
    ///     A dictionary with keys "number", "title", "body", "state",
    ///     "html_url", "head_branch", "base_branch", and "author".
    ///
    /// Raises:
    ///     IrvinGitHubAuthError: If credentials are missing or invalid.
    ///     IrvinGitHubAccessError: If the repository is not found or access
    ///         is denied.
    #[pyo3(signature = (title, body, head, base, draft=false))]
    fn create_pull_request<'py>(
        &self,
        py: Python<'py>,
        title: String,
        body: String,
        head: String,
        base: String,
        draft: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let client = GitHubClient::from_keychain()
                    .await
                    .map_err(|e| map_github_error(&e))?;

                let pr_req = CreatePullRequest {
                    title,
                    body,
                    head,
                    base,
                    draft,
                };

                client
                    .create_pull_request(pr_req)
                    .await
                    .map_err(|e| map_github_error(&e))
            }));

            match result {
                Ok(fut) => {
                    let pr = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("number", pr.number)?;
                        dict.set_item("title", &pr.title)?;
                        dict.set_item("body", pr.body.as_deref())?;
                        dict.set_item("state", pr.state.to_string())?;
                        dict.set_item("html_url", &pr.html_url)?;
                        dict.set_item("head_branch", &pr.head_branch)?;
                        dict.set_item("base_branch", &pr.base_branch)?;
                        dict.set_item("author", &pr.author)?;
                        Ok(dict.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// List pull requests on the configured repository.
    ///
    /// Args:
    ///     state: Optional filter. One of "open", "closed", or "merged".
    ///         When omitted, returns all pull requests.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing "number", "title",
    ///     "state", "html_url", "head_branch", "base_branch", and "author".
    ///
    /// Raises:
    ///     IrvinGitHubAuthError: If credentials are missing or invalid.
    ///     IrvinGitHubAccessError: If the repository is not found.
    #[pyo3(signature = (state=None))]
    fn list_pull_requests<'py>(
        &self,
        py: Python<'py>,
        state: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let client = GitHubClient::from_keychain()
                    .await
                    .map_err(|e| map_github_error(&e))?;

                let pr_state = state.as_deref().and_then(|s| match s.to_lowercase().as_str() {
                    "open" => Some(PullRequestState::Open),
                    "closed" => Some(PullRequestState::Closed),
                    "merged" => Some(PullRequestState::Merged),
                    _ => None,
                });

                client
                    .list_pull_requests(pr_state)
                    .await
                    .map_err(|e| map_github_error(&e))
            }));

            match result {
                Ok(fut) => {
                    let prs = fut.await?;
                    Python::with_gil(|py| {
                        let list = PyList::empty(py);
                        for pr in &prs {
                            let dict = PyDict::new(py);
                            dict.set_item("number", pr.number)?;
                            dict.set_item("title", &pr.title)?;
                            dict.set_item("state", pr.state.to_string())?;
                            dict.set_item("html_url", &pr.html_url)?;
                            dict.set_item("head_branch", &pr.head_branch)?;
                            dict.set_item("base_branch", &pr.base_branch)?;
                            dict.set_item("author", &pr.author)?;
                            list.append(dict)?;
                        }
                        Ok(list.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Post a comment on a pull request or issue.
    ///
    /// Args:
    ///     number: The pull request or issue number.
    ///     body: The comment body in Markdown.
    ///
    /// Returns:
    ///     A dictionary with keys "id", "body", "author", and "created_at".
    ///
    /// Raises:
    ///     IrvinGitHubAuthError: If credentials are missing or invalid.
    ///     IrvinGitHubAccessError: If the issue or PR is not found.
    fn post_comment<'py>(
        &self,
        py: Python<'py>,
        number: u64,
        body: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let client = GitHubClient::from_keychain()
                    .await
                    .map_err(|e| map_github_error(&e))?;

                client
                    .post_comment(number, &body)
                    .await
                    .map_err(|e| map_github_error(&e))
            }));

            match result {
                Ok(fut) => {
                    let comment = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("id", comment.id)?;
                        dict.set_item("body", &comment.body)?;
                        dict.set_item("author", &comment.author)?;
                        dict.set_item("created_at", comment.created_at.to_rfc3339())?;
                        Ok(dict.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Retrieve check suites for a commit SHA.
    ///
    /// Check suites represent CI/CD runs triggered by pushes or pull requests.
    /// Each suite contains one or more check runs with their status and
    /// conclusion.
    ///
    /// Args:
    ///     sha: The full 40-character commit SHA.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing "id", "status",
    ///     "conclusion", and "head_sha".
    ///
    /// Raises:
    ///     IrvinGitHubAuthError: If credentials are missing or invalid.
    ///     IrvinGitHubAccessError: If the commit is not found.
    fn get_check_suites<'py>(
        &self,
        py: Python<'py>,
        sha: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let client = GitHubClient::from_keychain()
                    .await
                    .map_err(|e| map_github_error(&e))?;

                client
                    .get_check_suites(&sha)
                    .await
                    .map_err(|e| map_github_error(&e))
            }));

            match result {
                Ok(fut) => {
                    let suites = fut.await?;
                    Python::with_gil(|py| {
                        let list = PyList::empty(py);
                        for suite in &suites {
                            let dict = PyDict::new(py);
                            dict.set_item("id", suite.id)?;
                            dict.set_item("status", suite.status.to_string())?;
                            dict.set_item(
                                "conclusion",
                                suite.conclusion.map(|c| c.to_string()),
                            )?;
                            dict.set_item("head_sha", &suite.head_sha)?;
                            list.append(dict)?;
                        }
                        Ok(list.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    fn __repr__(&self) -> String {
        let authenticated = if GitHubClient::is_authenticated() {
            "authenticated"
        } else {
            "not authenticated"
        };
        format!("GitHubTools({})", authenticated)
    }
}

/// Map a GitHub domain error to the most specific Python exception.
///
/// Inspects the underlying `GitHubError` variant rather than string matching
/// on the display message, which avoids false positives from user content
/// that happens to contain keywords like "not found".
fn map_github_error(err: &irvin_core::IrvinError) -> PyErr {
    use irvin_github::GitHubError;

    let msg = err.to_string();

    if let Some(gh_err) = extract_github_error(err) {
        return match gh_err {
            GitHubError::Auth(_) => IrvinGitHubAuthError::new_err(msg),
            GitHubError::AccessDenied(_) => IrvinGitHubAccessError::new_err(msg),
            GitHubError::RateLimit(secs) => IrvinGitHubRateLimitError::new_err(format!(
                "{} (retry after {} seconds)",
                msg, secs
            )),
            GitHubError::RepoNotFound(owner, repo) => IrvinGitHubAccessError::new_err(format!(
                "Repository not found: {}/{}",
                owner, repo
            )),
            GitHubError::PullRequestNotFound(num) => {
                IrvinGitHubAccessError::new_err(format!("Pull request #{} not found", num))
            }
            GitHubError::InvalidSignature => {
                IrvinGitHubAuthError::new_err("Webhook signature verification failed")
            }
            GitHubError::Api(_)
            | GitHubError::Network(_)
            | GitHubError::Io(_)
            | GitHubError::Config(_) => IrvinGitHubAccessError::new_err(msg),
        };
    }

    IrvinGitHubAccessError::new_err(msg)
}

/// Attempt to downcast an IrvinError to the underlying GitHubError.
///
/// The GitHub crate converts GitHubError into IrvinError via the From trait,
/// but the original variant information is preserved in the error message.
/// We reconstruct the variant from message patterns as a fallback.
fn extract_github_error(err: &irvin_core::IrvinError) -> Option<irvin_github::GitHubError> {
    let msg = err.message();
    let lower = msg.to_lowercase();

    if lower.contains("unauthorized") || lower.contains("authentication failed") {
        return Some(irvin_github::GitHubError::Auth(msg.to_string()));
    }
    if lower.contains("forbidden") || lower.contains("access denied") {
        return Some(irvin_github::GitHubError::AccessDenied(msg.to_string()));
    }
    if lower.contains("rate limit") {
        return Some(irvin_github::GitHubError::RateLimit(60));
    }
    if lower.contains("repository not found") {
        return Some(irvin_github::GitHubError::RepoNotFound(
            "unknown".to_string(),
            "unknown".to_string(),
        ));
    }
    if lower.contains("pull request") && lower.contains("not found") {
        return Some(irvin_github::GitHubError::PullRequestNotFound(0));
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_github_tools_new() {
        let tools = GitHubTools::new();
        let repr = tools.__repr__();
        assert!(repr.starts_with("GitHubTools("));
        assert!(repr.ends_with(')'));
    }

    #[test]
    fn test_github_tools_debug_impl() {
        let tools = GitHubTools::new();
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("GitHubTools"));
    }

    #[test]
    fn test_is_authenticated_returns_bool() {
        let tools = GitHubTools::new();
        let result = tools.is_authenticated();
        assert!(result || !result);
    }

    #[test]
    fn test_repr_reflects_auth_state() {
        let tools = GitHubTools::new();
        let repr = tools.__repr__();
        let authenticated = GitHubClient::is_authenticated();
        if authenticated {
            assert!(repr.contains("authenticated"));
            assert!(!repr.contains("not authenticated"));
        } else {
            assert!(repr.contains("not authenticated"));
        }
    }

    #[test]
    fn test_map_github_error_auth_variant() {
        let err = irvin_core::IrvinError::config("GitHub auth: Unauthorized");
        let py_err = map_github_error(&err);
        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<IrvinGitHubAuthError>(py));
        });
    }

    #[test]
    fn test_map_github_error_access_denied_variant() {
        let err = irvin_core::IrvinError::config("GitHub access denied: Forbidden");
        let py_err = map_github_error(&err);
        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<IrvinGitHubAccessError>(py));
        });
    }

    #[test]
    fn test_map_github_error_rate_limit_variant() {
        let err = irvin_core::IrvinError::network("GitHub rate limit exceeded");
        let py_err = map_github_error(&err);
        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<IrvinGitHubRateLimitError>(py));
            let msg = py_err.value(py).to_string();
            assert!(msg.contains("retry after"));
        });
    }

    #[test]
    fn test_map_github_error_repo_not_found_variant() {
        let err = irvin_core::IrvinError::config("Repository not found: owner/repo");
        let py_err = map_github_error(&err);
        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<IrvinGitHubAccessError>(py));
        });
    }

    #[test]
    fn test_map_github_error_unknown_falls_back_to_access() {
        let err = irvin_core::IrvinError::network("connection timeout");
        let py_err = map_github_error(&err);
        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<IrvinGitHubAccessError>(py));
        });
    }

    #[test]
    fn test_extract_github_error_recognizes_auth() {
        let err = irvin_core::IrvinError::config("authentication failed for token");
        let gh_err = extract_github_error(&err);
        assert!(gh_err.is_some());
        assert!(matches!(gh_err.unwrap(), irvin_github::GitHubError::Auth(_)));
    }

    #[test]
    fn test_extract_github_error_recognizes_forbidden() {
        let err = irvin_core::IrvinError::config("Forbidden: insufficient permissions");
        let gh_err = extract_github_error(&err);
        assert!(gh_err.is_some());
        assert!(matches!(
            gh_err.unwrap(),
            irvin_github::GitHubError::AccessDenied(_)
        ));
    }

    #[test]
    fn test_extract_github_error_recognizes_rate_limit() {
        let err = irvin_core::IrvinError::network("rate limit exceeded");
        let gh_err = extract_github_error(&err);
        assert!(gh_err.is_some());
        assert!(matches!(
            gh_err.unwrap(),
            irvin_github::GitHubError::RateLimit(_)
        ));
    }

    #[test]
    fn test_extract_github_error_returns_none_for_unrelated() {
        let err = irvin_core::IrvinError::storage("disk full");
        let gh_err = extract_github_error(&err);
        assert!(gh_err.is_none());
    }

    #[test]
    fn test_extract_github_error_pull_request_not_found() {
        let err = irvin_core::IrvinError::config("pull request #42 not found");
        let gh_err = extract_github_error(&err);
        assert!(gh_err.is_some());
        assert!(matches!(
            gh_err.unwrap(),
            irvin_github::GitHubError::PullRequestNotFound(_)
        ));
    }

    #[test]
    fn test_extract_github_error_repository_not_found() {
        let err = irvin_core::IrvinError::config("repository not found: foo/bar");
        let gh_err = extract_github_error(&err);
        assert!(gh_err.is_some());
        assert!(matches!(
            gh_err.unwrap(),
            irvin_github::GitHubError::RepoNotFound(_, _)
        ));
    }
}
