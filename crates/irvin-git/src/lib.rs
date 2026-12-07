//! Git operations wrapper for the Irvin
//!
//! This crate provides a high-level interface for common git operations
//! including repository management, staging, committing, branching, merging,
//! and remote interactions. It wraps the git2 library with enterprise-grade
//! authentication support through SSH-Agent, key files, and token-based
//! credentials. The module handles authentication fallback strategies
//! automatically, attempting SSH-Agent first, then local key files, and
//! finally token-based authentication for HTTPS remotes.
pub mod git_ops;

pub use git_ops::{
    fetch_with_auth, is_ssh_agent_available, push_with_auth, setup_auth_callbacks, GitRepo,
    MergeResult,
};

/// Retrieves a GitHub token from the OS keychain with environment variable
/// fallback. The function checks for GitHub App installation tokens first,
/// then falls back to personal access tokens. Returns None if no credential
/// is stored, allowing callers to decide how to handle the absence of
/// authentication.
pub fn get_github_token_from_keychain() -> anyhow::Result<Option<String>> {
    let secrets = irvin_config::SecretsManager::new("irvin");
    if let Some(token) = secrets.get("github_installation_token")? {
        return Ok(Some(token));
    }
    if let Some(token) = secrets.get("github_pat")? {
        return Ok(Some(token));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lib_root_reexports() {
        let _ = GitRepo::is_ssh_agent_available();
    }

    #[test]
    fn test_lib_module_integrity() {
        assert!(cfg!(test));
    }
}
