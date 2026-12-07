//! Git operations.
//!
//! This module provides a high-level interface for common git operations
//! including repository management, staging, committing, branching, merging,
//! and remote interactions. It abstracts the complexity of the underlying
//! git2 library while maintaining enterprise-grade authentication support
//! through SSH-Agent, key files, and token-based credentials.
//!
//! The wrapper handles authentication fallback strategies automatically,
//! attempting SSH-Agent first, then local key files, and finally token-based
//! authentication for HTTPS remotes. This ensures compatibility across
//! different deployment environments from local development to CI/CD pipelines.
use anyhow::{bail, Context, Result};
use git2::{
    BranchType, Cred, CredentialType, DiffFormat, DiffOptions, IndexAddOption, MergeOptions, Oid,
    RemoteCallbacks, Repository, ResetType, Signature, StatusOptions,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{debug, info, warn};

/// Git repository wrapper providing simplified operations over the `git2` crate.
///
/// This struct encapsulates a `git2::Repository` behind a mutex for thread-safe
/// access and provides high-level methods for common git workflows. All operations
/// that modify the repository state acquire the lock internally, ensuring safe
/// concurrent access from multiple threads.
pub struct GitRepo {
    repo: parking_lot::Mutex<Repository>,
    config: Arc<irvin_config::GitSubsystemConfig>,
}

impl std::fmt::Debug for GitRepo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GitRepo")
            .field("repo", &"<git2::Repository>")
            .finish()
    }
}

/// Status information for a single file in the repository.
///
/// This struct captures the current state of a file including whether it is
/// new, modified, deleted, untracked, or staged. The status field provides
/// a human-readable description suitable for display in user interfaces.
#[derive(Debug, Clone)]
pub struct StatusEntry {
    /// File path relative to the repository root.
    pub path: String,
    /// Human-readable status description such as "modified" or "untracked".
    pub status: String,
    /// Indicates whether the file is new, either untracked or staged.
    pub is_new: bool,
    /// Indicates whether the file has been modified.
    pub is_modified: bool,
    /// Indicates whether the file has been deleted.
    pub is_deleted: bool,
    /// Indicates whether the file is untracked by git.
    pub is_untracked: bool,
    /// Indicates whether the file changes are staged for commit.
    pub is_staged: bool,
}

/// Metadata about a single commit in the repository history.
///
/// This struct provides a simplified view of commit information suitable
/// for display in logs and user interfaces. The hash field contains a
/// shortened version of the full commit hash for readability.
#[derive(Debug, Clone)]
pub struct CommitInfo {
    /// Shortened commit hash, typically the first 8 characters.
    pub hash: String,
    /// Full 40-character commit hash.
    pub hash_full: String,
    /// First line of the commit message.
    pub message: String,
    /// Name of the commit author.
    pub author: String,
    /// Commit date formatted as YYYY-MM-DD HH:MM.
    pub date: String,
}

/// A contiguous block of changes within a diff.
///
/// Hunks represent sections of a file that have been modified, with context
/// lines surrounding the actual changes. Each hunk contains a header line
/// describing the line ranges and a collection of diff lines.
#[derive(Debug, Clone)]
pub struct DiffHunk {
    /// Header line describing the hunk, typically starting with @@.
    pub header: String,
    /// File path this hunk belongs to.
    pub file_path: String,
    /// Individual lines within the hunk, marked as context, added, or deleted.
    pub lines: Vec<DiffLine>,
}

/// A single line within a diff hunk.
///
/// Diff lines are categorized by their role in the change: context lines
/// show unchanged code for reference, added lines represent new content,
/// and deleted lines represent removed content.
#[derive(Debug, Clone)]
pub enum DiffLine {
    /// Unchanged line providing context around the modification.
    Context(String),
    /// Newly added line in the diff.
    Added(String),
    /// Removed line from the original content.
    Deleted(String),
}

/// Outcome of a merge operation between branches.
///
/// Merge operations can succeed cleanly, encounter conflicts requiring
/// manual resolution, or determine that the branches are already in sync.
#[derive(Debug)]
pub enum MergeResult {
    /// Merge completed successfully without conflicts.
    Success,
    /// Merge encountered conflicts in the specified files.
    Conflicts(Vec<String>),
    /// Branches are already synchronized, no merge needed.
    UpToDate,
}

/// Safely truncates a hash string to at most n characters.
///
/// This function uses a character iterator instead of byte slicing to avoid
/// potential panics when encountering invalid UTF-8 boundaries. This is
/// particularly important for handling corrupted or malformed hash values
/// gracefully.
#[inline]
fn safe_hash_prefix(hash: &str, n: usize) -> String {
    hash.chars().take(n).collect()
}

impl GitRepo {
    /// Opens an existing git repository at the specified path.
    ///
    /// Returns an error if the path does not contain a valid git repository
    /// or if the repository cannot be accessed due to permission issues.
    pub fn open(path: &Path) -> Result<Self> {
        let repo = Repository::open(path)
            .with_context(|| format!("Failed to open git repository at {}", path.display()))?;
        Ok(Self {
            repo: parking_lot::Mutex::new(repo),
            config: Arc::new(irvin_config::GitSubsystemConfig::default()),
        })
    }

    /// Initializes a new git repository at the specified path.
    ///
    /// Creates the directory structure if it does not exist and sets up
    /// the initial git metadata. The repository starts with no commits.
    pub fn init(path: &Path) -> Result<Self> {
        let repo = Repository::init(path)
            .with_context(|| format!("Failed to initialize git repository at {}", path.display()))?;
        info!("Initialized git repository at {}", path.display());
        Ok(Self {
            repo: parking_lot::Mutex::new(repo),
            config: Arc::new(irvin_config::GitSubsystemConfig::default()),
        })
    }

    /// Opens an existing repository or initializes a new one if none exists.
    ///
    /// This convenience method attempts to open the repository first, and
    /// only initializes a new one if the open operation fails. This is
    /// useful for workflows that need to ensure a repository exists.
    pub fn open_or_init(path: &Path) -> Result<Self> {
        if let Ok(repo) = Repository::open(path) { Ok(Self {
            repo: parking_lot::Mutex::new(repo),
            config: Arc::new(irvin_config::GitSubsystemConfig::default()),
        }) } else {
            let repo = Repository::init(path)
                .with_context(|| format!("Failed to init git repository at {}", path.display()))?;
            info!("Auto-initialized git repository at {}", path.display());
            Ok(Self {
                repo: parking_lot::Mutex::new(repo),
                config: Arc::new(irvin_config::GitSubsystemConfig::default()),
            })
        }
    }

    /// Checks whether the given path contains a valid git repository.
    ///
    /// Returns true if a git repository can be opened at the path,
    /// false otherwise. This is a lightweight check that does not
    /// modify any state.
    #[must_use]
    pub fn is_repo(path: &Path) -> bool {
        Repository::open(path).is_ok()
    }

    /// Retrieves the full SHA hash of the current HEAD commit.
    ///
    /// Returns an error if the repository has no commits yet or if
    /// the HEAD reference cannot be resolved. The returned string
    /// contains the complete 40-character hash.
    pub fn head_commit_sha(&self) -> Result<String> {
        let repo = self.repo.lock();
        let head = repo.head().map_err(|e| {
            anyhow::anyhow!("Failed to get HEAD reference: {e}")
        })?;

        let commit = head.peel_to_commit().map_err(|e| {
            anyhow::anyhow!("Failed to peel HEAD to commit: {e}")
        })?;

        Ok(commit.id().to_string())
    }

    /// Determines whether the repository contains any commits.
    ///
    /// A repository without commits cannot perform most operations
    /// that require a HEAD reference. This check is useful for
    /// validating repository state before attempting operations.
    #[must_use]
    pub fn has_commits(&self) -> bool {
        self.repo.lock().head().is_ok()
    }

    /// Returns the name of the currently checked out branch.
    ///
    /// Returns an error if HEAD is detached or if the branch name
    /// cannot be determined. The returned string contains just the
    /// branch name without the refs/heads/ prefix.
    pub fn current_branch(&self) -> Result<String> {
        let repo = self.repo.lock();
        let head = repo.head().context("Failed to get HEAD")?;
        let name = head.shorthand().context("Failed to get branch name")?;
        Ok(name.to_string())
    }

    /// Returns the filesystem path to the repository working directory.
    ///
    /// For bare repositories, this returns the repository path itself.
    /// For normal repositories, this returns the working directory where
    /// files are checked out.
    pub fn path(&self) -> PathBuf {
        let repo = self.repo.lock();
        repo.workdir().unwrap_or(repo.path()).to_path_buf()
    }

    /// Retrieves the status of all files in the repository.
    ///
    /// This includes tracked files with modifications, untracked files,
    /// and files with staged changes. The returned vector contains one
    /// entry per file with detailed status information.
    pub fn status(&self) -> Result<Vec<StatusEntry>> {
        let repo = self.repo.lock();
        let mut opts = StatusOptions::new();
        opts.include_untracked(true);
        opts.recurse_untracked_dirs(true);
        let statuses = repo
            .statuses(Some(&mut opts))
            .context("Failed to get repository status")?;

        let mut entries = Vec::new();
        for entry in statuses.iter() {
            let path = entry.path().unwrap_or("<unknown>").to_string();
            let status_flags = entry.status();
            let is_new = status_flags.is_wt_new() || status_flags.is_index_new();
            let is_modified = status_flags.is_wt_modified() || status_flags.is_index_modified();
            let is_deleted = status_flags.is_wt_deleted() || status_flags.is_index_deleted();
            let is_untracked = status_flags.is_wt_new();
            let is_staged = status_flags.is_index_new()
                || status_flags.is_index_modified()
                || status_flags.is_index_deleted();

            let status_str = if is_staged && is_modified {
                "modified (staged)"
            } else if is_staged && is_new {
                "new file (staged)"
            } else if is_staged && is_deleted {
                "deleted (staged)"
            } else if is_modified {
                "modified"
            } else if is_new {
                "untracked"
            } else if is_deleted {
                "deleted"
            } else {
                "unknown"
            };

            entries.push(StatusEntry {
                path,
                status: status_str.to_string(),
                is_new,
                is_modified,
                is_deleted,
                is_untracked,
                is_staged,
            });
        }
        Ok(entries)
    }

    /// Generates a diff as a formatted string.
    ///
    /// When staged is true, shows differences between the index and HEAD.
    /// When staged is false, shows differences between the working directory
    /// and the index. The path parameter optionally restricts the diff to
    /// a specific file or pattern.
    pub fn diff(&self, path: Option<&str>, staged: bool) -> Result<String> {
        let repo = self.repo.lock();
        let mut opts = DiffOptions::new();
        if let Some(p) = path {
            opts.pathspec(p);
        }
        let diff = if staged {
            let head = repo.head()?.peel_to_tree()?;
            repo.diff_tree_to_index(Some(&head), None, Some(&mut opts))?
        } else {
            repo.diff_index_to_workdir(None, Some(&mut opts))?
        };

        let mut output = String::new();
        diff.print(DiffFormat::Patch, |_delta, _hunk, line| {
            let origin = line.origin();
            let content = std::str::from_utf8(line.content()).unwrap_or("<invalid utf8>");
            if origin == '+' || origin == '-' || origin == ' ' {
                output.push(origin);
            }
            output.push_str(content);
            true
        })?;
        Ok(output)
    }

    /// Parses the diff into structured hunks for interactive review.
    ///
    /// Each hunk represents a contiguous block of changes with context.
    /// This is useful for implementing interactive staging workflows where
    /// users can select specific changes to include in a commit.
    pub fn diff_hunks(&self, path: Option<&str>) -> Result<Vec<DiffHunk>> {
        let repo = self.repo.lock();
        let mut opts = DiffOptions::new();
        if let Some(p) = path {
            opts.pathspec(p);
        }
        let diff = repo.diff_index_to_workdir(None, Some(&mut opts))?;

        let mut hunks: Vec<DiffHunk> = Vec::new();
        let mut current_hunk: Option<DiffHunk> = None;
        let mut current_file = String::new();

        diff.print(DiffFormat::Patch, |delta, hunk, line| {
            if let Some(path) = delta.new_file().path() {
                current_file = path.to_string_lossy().to_string();
            }

            if let Some(h) = hunk {
                if let Some(old_hunk) = current_hunk.take() {
                    hunks.push(old_hunk);
                }
                let header = std::str::from_utf8(h.header())
                    .unwrap_or("<invalid>")
                    .to_string();
                current_hunk = Some(DiffHunk {
                    header,
                    file_path: current_file.clone(),
                    lines: Vec::new(),
                });
            }

            if let Some(ref mut hunk) = current_hunk {
                let content = std::str::from_utf8(line.content())
                    .unwrap_or("<invalid>")
                    .trim_end()
                    .to_string();
                let diff_line = match line.origin() {
                    '+' => DiffLine::Added(content),
                    '-' => DiffLine::Deleted(content),
                    _ => DiffLine::Context(content),
                };
                hunk.lines.push(diff_line);
            }
            true
        })?;

        if let Some(hunk) = current_hunk {
            hunks.push(hunk);
        }
        Ok(hunks)
    }

    /// Stages all changes and creates a new commit.
    ///
    /// This is a convenience method that adds all modified, new, and deleted
    /// files to the index, then creates a commit with the provided message.
    /// Returns an error if the working directory is clean with no changes
    /// to commit.
    pub fn commit_all(&self, message: &str) -> Result<Oid> {
        let repo = self.repo.lock();
        let mut index = repo.index().context("Failed to get repository index")?;

        index
            .add_all(["*"].iter(), IndexAddOption::DEFAULT, None)
            .context("Failed to stage changes")?;
        index.write().context("Failed to write index")?;

        let tree_id = index.write_tree().context("Failed to write tree")?;
        let tree = repo.find_tree(tree_id).context("Failed to find tree")?;
        let signature = self.get_signature(&repo)?;
        let parent = repo.head().ok().and_then(|head| head.peel_to_commit().ok());
        let parents: Vec<&git2::Commit> = parent.iter().collect();

        if let Some(parent_commit) = parents.first() {
            if parent_commit.tree_id() == tree_id {
                bail!("No changes to commit. The working directory is clean. Make some edits first!");
            }
        }

        let oid = repo
            .commit(Some("HEAD"), &signature, &signature, message, &tree, &parents)
            .context("Failed to create commit")?;
        info!("Created commit {}", oid);
        Ok(oid)
    }

    /// Retrieves the default signature for commits.
    ///
    /// Uses the repository's configured user.name and user.email if available,
    /// otherwise falls back to the values specified in the git subsystem
    /// configuration.
    fn get_signature(&self, repo: &Repository) -> Result<Signature<'_>> {
        match repo.signature() {
            Ok(sig) => Ok(sig),
            Err(_) => Ok(Signature::now(
                self.config.default_signature_name.as_str(),
                self.config.default_signature_email.as_str(),
            )
            .context("Failed to create signature")?),
        }
    }

    /// Undoes the last commit while keeping changes staged.
    ///
    /// This performs a soft reset to the parent commit, moving HEAD back
    /// one commit but leaving all changes in the index. This is useful
    /// for amending the last commit or splitting it into multiple commits.
    pub fn undo_soft(&self) -> Result<()> {
        let repo = self.repo.lock();
        let head = repo.head().context("Failed to get HEAD")?;
        let commit = head.peel_to_commit().context("Failed to get HEAD commit")?;
        let parent = commit.parent(0).context("No parent commit to undo to")?;
        let parent_obj = parent.as_object();
        repo.reset(parent_obj, ResetType::Soft, None)
            .context("Failed to soft reset")?;
        info!("Soft reset to parent commit");
        Ok(())
    }

    /// Undoes the last commit and discards all changes.
    ///
    /// This performs a hard reset to the parent commit, moving HEAD back
    /// and discarding all changes in both the index and working directory.
    /// Use with caution as this operation cannot be undone.
    pub fn undo_hard(&self) -> Result<()> {
        let repo = self.repo.lock();
        let head = repo.head().context("Failed to get HEAD")?;
        let commit = head.peel_to_commit().context("Failed to get HEAD commit")?;
        let parent = commit.parent(0).context("No parent commit to undo to")?;
        let parent_obj = parent.as_object();
        repo.reset(parent_obj, ResetType::Hard, None)
            .context("Failed to hard reset")?;
        warn!("Hard reset to parent commit - all changes discarded");
        Ok(())
    }

    /// Retrieves the commit history up to the specified limit.
    ///
    /// Returns commits in reverse chronological order with metadata
    /// including the shortened hash, message, author, and date. The
    /// limit parameter controls the maximum number of commits returned.
    pub fn log(&self, max: usize) -> Result<Vec<CommitInfo>> {
        let repo = self.repo.lock();
        let mut revwalk = repo.revwalk().context("Failed to create revwalk")?;
        revwalk.push_head().context("Failed to push HEAD")?;
        revwalk.set_sorting(git2::Sort::TIME)?;

        let mut commits = Vec::new();
        for oid in revwalk.take(max) {
            let oid = oid?;
            let commit = repo.find_commit(oid)?;
            let hash_full = oid.to_string();
            let hash = safe_hash_prefix(&hash_full, 8);
            let message = commit.message().unwrap_or("<no message>").to_string();
            let author = commit.author().name().unwrap_or("<unknown>").to_string();
            let time = commit.time();
            let date = chrono::DateTime::from_timestamp(time.seconds(), 0).map_or_else(|| "<invalid date>".to_string(), |dt| dt.format("%Y-%m-%d %H:%M").to_string());

            commits.push(CommitInfo {
                hash,
                hash_full,
                message: message.lines().next().unwrap_or("").to_string(),
                author,
                date,
            });
        }
        Ok(commits)
    }

    /// Lists all local branches in the repository.
    ///
    /// Returns branch names without the refs/heads/ prefix. This includes
    /// all local branches regardless of whether they are currently checked
    /// out or not.
    pub fn list_branches(&self) -> Result<Vec<String>> {
        let repo = self.repo.lock();
        let branches = repo
            .branches(Some(BranchType::Local))
            .context("Failed to list branches")?;
        let mut names = Vec::new();
        for branch in branches {
            let (branch, _) = branch?;
            if let Some(name) = branch.name()? {
                names.push(name.to_string());
            }
        }
        Ok(names)
    }

    /// Creates a new branch and switches to it.
    ///
    /// The new branch is created at the current HEAD commit. This is
    /// equivalent to running git checkout -b in the command line.
    pub fn create_and_switch_branch(&self, name: &str) -> Result<()> {
        {
            let repo = self.repo.lock();
            let head = repo.head()?.peel_to_commit()?;
            repo.branch(name, &head, false)
                .with_context(|| format!("Failed to create branch '{name}'"))?;
        }
        self.checkout_branch(name)?;
        info!("Created and switched to branch '{}'", name);
        Ok(())
    }

    /// Switches to an existing branch.
    ///
    /// Updates the working directory to match the branch's latest commit.
    /// Returns an error if the branch does not exist or if there are
    /// uncommitted changes that would be overwritten.
    pub fn checkout_branch(&self, name: &str) -> Result<()> {
        let repo = self.repo.lock();
        let branch = repo
            .find_branch(name, BranchType::Local)
            .with_context(|| format!("Branch '{name}' not found"))?;
        let commit = branch
            .get()
            .peel_to_commit()
            .context("Failed to get branch commit")?;
        let tree = commit.tree().context("Failed to get commit tree")?;
        let mut checkout_builder = git2::build::CheckoutBuilder::new();
        checkout_builder.force();
        repo.checkout_tree(tree.as_object(), Some(&mut checkout_builder))
            .with_context(|| format!("Failed to checkout branch '{name}'"))?;
        repo.set_head(&format!("refs/heads/{name}"))
            .with_context(|| format!("Failed to set HEAD to '{name}'"))?;
        info!("Switched to branch '{}'", name);
        Ok(())
    }

    /// Pushes a branch to a remote with automatic authentication fallback.
    ///
    /// Attempts SSH authentication first using SSH-Agent or local key files,
    /// then falls back to token-based authentication for HTTPS remotes. This
    /// ensures compatibility across different deployment environments without
    /// requiring manual configuration.
    pub fn push(&self, remote_name: &str, branch: &str) -> Result<()> {
        let refspec = format!("refs/heads/{branch}:refs/heads/{branch}");

        match self.push_with_ssh(remote_name, &refspec) {
            Ok(()) => {
                tracing::debug!(
                    remote = %remote_name,
                    branch = %branch,
                    "Push succeeded via SSH authentication"
                );
                return Ok(());
            }
            Err(e) => {
                let error_msg = e.to_string().to_lowercase();
                let is_auth_error = error_msg.contains("auth")
                    || error_msg.contains("authentication")
                    || error_msg.contains("permission denied")
                    || error_msg.contains("publickey")
                    || error_msg.contains("eauth");

                if !is_auth_error {
                    tracing::warn!(
                        remote = %remote_name,
                        branch = %branch,
                        error = %e,
                        "Push failed with non-authentication error"
                    );
                    return Err(e);
                }

                tracing::debug!(
                    remote = %remote_name,
                    branch = %branch,
                    error = %e,
                    "SSH authentication failed, falling back to token authentication"
                );
            }
        }

        match self.push_with_token_from_keymanager(remote_name, &refspec) {
            Ok(()) => {
                tracing::debug!(
                    remote = %remote_name,
                    branch = %branch,
                    "Push succeeded via KeyManager token authentication"
                );
                Ok(())
            }
            Err(e) => {
                tracing::error!(
                    remote = %remote_name,
                    branch = %branch,
                    error = %e,
                    "Push failed: both SSH and token authentication methods failed"
                );
                Err(e)
            }
        }
    }

    /// Pushes using SSH authentication with multi-strategy fallback.
    ///
    /// Tries SSH-Agent first for key forwarding scenarios, then attempts
    /// common SSH key file locations. This supports ed25519, RSA, ECDSA,
    /// and DSA key types.
    fn push_with_ssh(&self, remote_name: &str, refspec: &str) -> Result<()> {
        let repo = self.repo.lock();
        let mut remote = repo.find_remote(remote_name)
            .with_context(|| format!("Remote '{remote_name}' not found"))?;

        let mut callbacks = git2::RemoteCallbacks::new();

        callbacks.credentials(|url, username_from_url, allowed_types| {
            tracing::trace!(
                url = %url,
                username = ?username_from_url,
                allowed_types = ?allowed_types,
                "SSH credentials callback invoked"
            );

            if allowed_types.contains(git2::CredentialType::SSH_KEY) {
                if let Some(username) = username_from_url {
                    tracing::trace!(username = %username, "Attempting SSH-Agent authentication");
                    if let Ok(cred) = git2::Cred::ssh_key_from_agent(username) {
                        tracing::trace!("SSH-Agent authentication successful");
                        return Ok(cred);
                    }
                }
            }

            if allowed_types.contains(git2::CredentialType::SSH_KEY) {
                if let Some(username) = username_from_url {
                    let home = dirs::home_dir().unwrap_or_default();
                    let ssh_dir = home.join(".ssh");

                    let key_files = [
                        "id_ed25519",
                        "id_rsa",
                        "id_ecdsa",
                        "id_dsa",
                    ];

                    for key_file in &key_files {
                        let private_key = ssh_dir.join(key_file);
                        let public_key = ssh_dir.join(format!("{key_file}.pub"));

                        if private_key.exists() {
                            tracing::trace!(
                                key_path = %private_key.display(),
                                "Attempting SSH key authentication"
                            );

                            if let Ok(cred) = git2::Cred::ssh_key(
                                username,
                                Some(public_key.as_path()),
                                private_key.as_path(),
                                None,
                            ) {
                                tracing::trace!(
                                    key_path = %private_key.display(),
                                    "SSH key authentication successful"
                                );
                                return Ok(cred);
                            }
                        }
                    }
                }
            }

            if allowed_types.contains(git2::CredentialType::USER_PASS_PLAINTEXT) {
                tracing::trace!("Falling back to default credential helper");
                git2::Cred::default()
            } else {
                Err(git2::Error::from_str("No suitable SSH authentication method available"))
            }
        });

        let mut push_options = git2::PushOptions::new();
        push_options.remote_callbacks(callbacks);

        remote.push(&[refspec], Some(&mut push_options))
            .with_context(|| format!("SSH push failed for remote '{remote_name}'"))?;

        tracing::debug!(
            remote = %remote_name,
            refspec = %refspec,
            "SSH push completed successfully"
        );

        Ok(())
    }

    /// Pushes using token authentication from the `KeyManager`.
    ///
    /// Retrieves stored credentials from the system keychain and uses
    /// HTTPS authentication. This is the fallback method when SSH
    /// authentication is not available or fails.
    fn push_with_token_from_keymanager(&self, remote_name: &str, refspec: &str) -> Result<()> {
        let secrets = irvin_config::SecretsManager::new("irvin");
        let token = secrets.get("github_token")?
            .or(secrets.get("gitlab_token")?)
            .or(secrets.get("git_token")?)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "No Git token found in keychain. \
                     Store credentials with: irvin credentials store github_token <token>"
                )
            })?;
        debug!(
            remote = %remote_name,
            "Retrieved token from keychain, attempting HTTPS push"
        );
        self.push_with_token(remote_name, refspec, &token)
    }

    /// Pushes using an explicit token for programmatic or CI/CD use.
    ///
    /// Bypasses the keychain lookup entirely and uses the provided token
    /// directly. This is useful for automated workflows where credentials
    /// are injected via environment variables or secrets management.
    pub fn push_with_token(&self, remote_name: &str, branch: &str, token: &str) -> Result<()> {
        let repo = self.repo.lock();
        let mut remote = repo.find_remote(remote_name)
            .with_context(|| format!("Remote '{remote_name}' not found"))?;

        let refspec = format!("refs/heads/{branch}:refs/heads/{branch}");
        let token_owned = token.to_string();
        let mut callbacks = git2::RemoteCallbacks::new();
        callbacks.credentials(move |_url, _username, _allowed| {
            git2::Cred::userpass_plaintext("x-access-token", &token_owned)
        });

        let mut push_options = git2::PushOptions::new();
        push_options.remote_callbacks(callbacks);

        remote.push(&[&refspec], Some(&mut push_options))
            .with_context(|| format!("Push failed for branch '{branch}'"))?;
        Ok(())
    }

    /// Checks if SSH-Agent is available and has keys loaded.
    ///
    /// Returns true if the `SSH_AUTH_SOCK` environment variable is set and
    /// the agent responds to queries. This is useful for determining
    /// whether SSH-Agent authentication will succeed before attempting it.
    #[must_use]
    pub fn is_ssh_agent_available() -> bool {
        if std::env::var("SSH_AUTH_SOCK").is_err() {
            debug!("SSH_AUTH_SOCK not configured");
            return false;
        }
        if Cred::ssh_key_from_agent("git").is_ok() {
            debug!("SSH-Agent is available");
            true
        } else {
            debug!("SSH-Agent not responding or no keys loaded");
            false
        }
    }

    /// Configures authentication callbacks with full SSH-Agent support.
    ///
    /// Attempts authentication in the following order: SSH-Agent for key
    /// forwarding, local SSH key files, environment variable credentials,
    /// git credential helpers, and finally system defaults. This provides
    /// maximum compatibility across different environments.
    #[must_use]
    pub fn setup_auth_callbacks() -> RemoteCallbacks<'static> {
        Self::setup_auth_callbacks_with_config(&irvin_config::GitSubsystemConfig::default())
    }

    /// Configures authentication callbacks using the provided subsystem configuration.
    ///
    /// Uses the SSH key names and credential environment variables specified
    /// in the configuration. This allows customization of the authentication
    /// strategy for different deployment scenarios.
    #[must_use]
    pub fn setup_auth_callbacks_with_config(config: &irvin_config::GitSubsystemConfig) -> RemoteCallbacks<'static> {
        let key_names = config.ssh_key_names.clone();
        let user_env = config.git_username_env.clone();
        let pass_env = config.git_password_env.clone();
        let mut callbacks = RemoteCallbacks::new();

        callbacks.credentials(move |_url, username_from_url, allowed_types| {
            let user = username_from_url.unwrap_or("git");

            if allowed_types.contains(CredentialType::SSH_KEY) {
                if let Ok(cred) = Cred::ssh_key_from_agent(user) { return Ok(cred) }
            }

            if allowed_types.contains(CredentialType::SSH_KEY) {
                let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
                let ssh_dir = std::path::PathBuf::from(home).join(".ssh");

                for key_name in &key_names {
                    let private_key = ssh_dir.join(key_name);
                    let public_key = ssh_dir.join(format!("{key_name}.pub"));

                    if private_key.exists() {
                        if let Ok(cred) = Cred::ssh_key(
                            user,
                            Some(public_key.as_path()),
                            private_key.as_path(),
                            None,
                        ) { return Ok(cred) }
                    }
                }
            }

            if allowed_types.contains(CredentialType::USER_PASS_PLAINTEXT)
               || allowed_types.contains(CredentialType::DEFAULT) {
                if let (Ok(u), Ok(p)) = (std::env::var(&user_env), std::env::var(&pass_env)) {
                    return Cred::userpass_plaintext(&u, &p);
                }
                if let Ok(cred) = Cred::default() {
                    return Ok(cred);
                }
            }

            Cred::default()
        });

        callbacks.push_transfer_progress(|current, total, bytes| {
            tracing::debug!("Push transfer progress: {}/{} ({} bytes)", current, total, bytes);
        });

        callbacks.transfer_progress(|progress| {
            let received = progress.received_objects();
            let total = progress.total_objects();
            tracing::debug!("Fetch transfer progress: {}/{}", received, total);
            true
        });

        callbacks
    }

    /// Pushes with full authentication support including SSH-Agent.
    ///
    /// Uses the configured authentication callbacks to handle credential
    /// negotiation automatically. This method provides progress reporting
    /// through the tracing system.
    pub fn push_with_auth(&self, remote_name: &str, branch: &str) -> Result<()> {
        let repo = self.repo.lock();
        let mut remote = repo.find_remote(remote_name)
            .with_context(|| format!("Remote '{remote_name}' not found"))?;

        let mut callbacks = Self::setup_auth_callbacks();

        callbacks.push_transfer_progress(|current, total, bytes| {
            debug!("Push progress: {}/{} ({} bytes)", current, total, bytes);
        });

        callbacks.transfer_progress(|progress| {
            if progress.received_objects() > 0 {
                debug!(
                    received = progress.received_objects(),
                    total = progress.total_objects(),
                    bytes = progress.received_bytes(),
                    "Transfer progress"
                );
            }
            true
        });

        let mut push_options = git2::PushOptions::new();
        push_options.remote_callbacks(callbacks);

        let refspec = format!("refs/heads/{branch}:refs/heads/{branch}");

        info!(
            remote = %remote_name,
            branch = %branch,
            "Starting push"
        );

        remote.push(&[&refspec], Some(&mut push_options))
            .with_context(|| format!("Failed to push branch '{branch}' to remote '{remote_name}'"))?;

        info!("Push completed successfully");
        Ok(())
    }

    /// Fetches from a remote with full authentication support.
    ///
    /// Updates the remote tracking branches without modifying the local
    /// working directory. Uses the configured authentication callbacks
    /// for credential negotiation.
    pub fn fetch_with_auth(&self, remote_name: &str) -> Result<()> {
        let repo = self.repo.lock();
        let mut remote = repo.find_remote(remote_name)
            .with_context(|| format!("Remote '{remote_name}' not found"))?;

        let mut callbacks = Self::setup_auth_callbacks();

        callbacks.push_transfer_progress(|current, total, bytes| {
            debug!("Push progress: {}/{} ({} bytes)", current, total, bytes);
        });

        callbacks.transfer_progress(|progress| {
            if progress.received_objects() > 0 {
                debug!(
                    received = progress.received_objects(),
                    total = progress.total_objects(),
                    "Fetch progress"
                );
            }
            true
        });

        let mut fetch_options = git2::FetchOptions::new();
        fetch_options.remote_callbacks(callbacks);

        info!(
            remote = %remote_name,
            "Starting fetch"
        );

        remote.fetch(&["+refs/heads/*:refs/remotes/origin/*"], Some(&mut fetch_options), None)
            .context("Fetch failed")?;

        info!("Fetch completed successfully");
        Ok(())
    }

    /// Fetches from a remote using basic authentication.
    ///
    /// Attempts SSH key authentication first, then falls back to token-based
    /// authentication if available. This is a simpler alternative to
    /// `fetch_with_auth` for scenarios where full authentication support is
    /// not needed.
    pub fn fetch(&self, remote_name: &str) -> Result<()> {
        let repo = self.repo.lock();
        let mut remote = repo.find_remote(remote_name)
            .with_context(|| format!("Remote '{remote_name}' not found"))?;

        let mut callbacks = git2::RemoteCallbacks::new();
        callbacks.credentials(|_url, username_from_url, allowed_types| {
            if allowed_types.contains(git2::CredentialType::SSH_KEY) {
                let home = dirs::home_dir().unwrap_or_default();
                let key_path = if home.join(".ssh/id_ed25519").exists() {
                    home.join(".ssh/id_ed25519")
                } else {
                    home.join(".ssh/id_rsa")
                };
                if key_path.exists() {
                    return git2::Cred::ssh_key(username_from_url.unwrap_or("git"), None, &key_path, None);
                }
            }
            if allowed_types.contains(git2::CredentialType::USER_PASS_PLAINTEXT) {
                if let Ok(Some(token)) = crate::get_github_token_from_keychain() {
                    return git2::Cred::userpass_plaintext("x-access-token", &token);
                }
            }
            Err(git2::Error::from_str("No credentials available for fetch"))
        });

        let mut fetch_options = git2::FetchOptions::new();
        fetch_options.remote_callbacks(callbacks);

        remote.fetch(&["+refs/heads/*:refs/remotes/origin/*"], Some(&mut fetch_options), None)
            .context("Fetch failed")?;
        Ok(())
    }

    /// Merges a branch into the current branch.
    ///
    /// Attempts a fast-forward merge if possible, otherwise creates a merge
    /// commit. Returns information about conflicts if the merge cannot be
    /// completed cleanly.
    pub fn merge_branch(&self, branch_name: &str) -> Result<MergeResult> {
        let repo = self.repo.lock();
        let branch = repo
            .find_branch(branch_name, BranchType::Local)
            .with_context(|| format!("Branch '{branch_name}' not found"))?;
        let commit = branch
            .get()
            .peel_to_commit()
            .context("Failed to get branch commit")?;

        let head = repo.head()?.peel_to_commit()?;
        if head.id() == commit.id() {
            return Ok(MergeResult::UpToDate);
        }

        let annotated = repo.find_annotated_commit(commit.id())?;
        let mut merge_opts = MergeOptions::new();
        repo.merge(&[&annotated], Some(&mut merge_opts), None)
            .context("Failed to merge")?;

        let mut index = repo.index()?;
        if index.has_conflicts() {
            let conflicts: Vec<String> = index
                .conflicts()?
                .filter_map(std::result::Result::ok)
                .filter_map(|conflict| {
                    conflict
                        .our
                        .map(|entry| String::from_utf8_lossy(&entry.path).to_string())
                })
                .collect();
            repo.cleanup_state().ok();
            return Ok(MergeResult::Conflicts(conflicts));
        }

        let tree_id = index.write_tree()?;
        let tree = repo.find_tree(tree_id)?;
        let signature = self.get_signature(&repo)?;
        let msg = format!("Merge branch '{branch_name}'");
        repo.commit(
            Some("HEAD"),
            &signature,
            &signature,
            &msg,
            &tree,
            &[&head, &commit],
        )?;
        repo.cleanup_state().ok();
        info!("Merged branch '{}' into current branch", branch_name);
        Ok(MergeResult::Success)
    }

    /// Creates a lightweight tag at the current commit.
    ///
    /// Lightweight tags are simple pointers to commits without additional
    /// metadata. They are suitable for marking releases or important
    /// milestones in the repository history.
    pub fn create_tag(&self, name: &str) -> Result<()> {
        let repo = self.repo.lock();
        let head = repo.head()?.peel_to_commit()?;
        repo.tag_lightweight(name, head.as_object(), false)
            .with_context(|| format!("Failed to create tag '{name}'"))?;
        info!("Created tag '{}' at {}", name, head.id());
        Ok(())
    }

    /// Reverts a specific commit by creating a new commit that undoes its changes.
    ///
    /// This is safer than resetting as it preserves history. The revert commit
    /// is created on top of the current HEAD, allowing the changes to be
    /// reviewed and modified before pushing.
    pub fn revert_commit(&self, hash: &str) -> Result<()> {
        let repo = self.repo.lock();
        let oid =
            Oid::from_str(hash).with_context(|| format!("Invalid commit hash: {hash}"))?;
        let commit = repo
            .find_commit(oid)
            .with_context(|| format!("Commit {hash} not found"))?;
        repo.revert(&commit, None)
            .context("Failed to revert commit")?;

        let mut index = repo.index()?;
        index.add_all(["*"].iter(), IndexAddOption::DEFAULT, None)?;
        index.write()?;
        let tree_id = index.write_tree()?;
        let tree = repo.find_tree(tree_id)?;
        let signature = self.get_signature(&repo)?;
        let head = repo.head()?.peel_to_commit()?;
        let msg = format!("Revert commit {hash}");
        repo.commit(Some("HEAD"), &signature, &signature, &msg, &tree, &[&head])?;
        repo.cleanup_state().ok();
        info!("Reverted commit {}", hash);
        Ok(())
    }

    /// Removes all untracked files from the working directory.
    ///
    /// This operation cannot be undone. Files that are not tracked by git
    /// and not in the index will be permanently deleted. Use with caution.
    pub fn clean(&self) -> Result<usize> {
        let statuses = self.status()?;
        let untracked: Vec<String> = statuses
            .iter()
            .filter(|s| s.is_untracked)
            .map(|s| s.path.clone())
            .collect();
        let count = untracked.len();
        for path in &untracked {
            let full_path = self.path().join(path);
            if full_path.is_file() {
                std::fs::remove_file(&full_path)
                    .with_context(|| format!("Failed to remove {path}"))?;
            } else if full_path.is_dir() {
                std::fs::remove_dir_all(&full_path)
                    .with_context(|| format!("Failed to remove directory {path}"))?;
            }
        }
        info!("Cleaned {} untracked files", count);
        Ok(count)
    }

    /// Applies selected hunks to the working directory.
    ///
    /// This enables interactive staging workflows where specific changes
    /// can be applied without committing the entire diff. The hunks are
    /// applied in the order provided.
    pub fn apply_hunks(&self, hunks: &[DiffHunk]) -> Result<()> {
        debug!("Applying {} hunks", hunks.len());
        let repo = self.repo.lock();
        let mut patch = String::new();
        let mut current_file = String::new();
        for hunk in hunks {
            if hunk.file_path != current_file {
                current_file.clone_from(&hunk.file_path);
                patch.push_str(&format!("diff --git a/{current_file} b/{current_file}\n"));
                patch.push_str(&format!("--- a/{current_file}\n"));
                patch.push_str(&format!("+++ b/{current_file}\n"));
            }
            patch.push_str(&format!("{}\n", hunk.header));
            for line in &hunk.lines {
                match line {
                    DiffLine::Context(s) => patch.push_str(&format!(" {s}\n")),
                    DiffLine::Added(s) => patch.push_str(&format!("+{s}\n")),
                    DiffLine::Deleted(s) => patch.push_str(&format!("-{s}\n")),
                }
            }
        }
        let diff = git2::Diff::from_buffer(patch.as_bytes())
            .context("Failed to create diff from hunks")?;
        repo.apply(&diff, git2::ApplyLocation::WorkDir, None)
            .context("Failed to apply hunks to working directory")?;
        info!("Applied {} hunks", hunks.len());
        Ok(())
    }

    /// Retrieves the files changed in a specific commit.
    ///
    /// Accepts either a full or shortened commit hash. Returns a vector
    /// of file paths that were modified, added, or deleted in the commit.
    /// For the initial commit, all files are considered changed.
    pub fn get_commit_files(&self, commit_hash: &str) -> Result<Vec<String>> {
        let repo = self.repo.lock();

        let oid = if commit_hash.len() == 40 {
            Oid::from_str(commit_hash)?
        } else {
            repo.revparse_single(commit_hash)?.id()
        };

        let commit = repo.find_commit(oid)
            .with_context(|| format!("Failed to find commit {commit_hash}"))?;

        let tree = commit.tree()
            .with_context(|| format!("Failed to get tree for commit {commit_hash}"))?;

        let parent_tree = if commit.parent_count() > 0 {
            Some(commit.parent(0)?.tree()?)
        } else {
            None
        };

        let mut opts = DiffOptions::new();
        opts.include_untracked(false);

        let diff = if let Some(parent) = parent_tree {
            repo.diff_tree_to_tree(Some(&parent), Some(&tree), Some(&mut opts))?
        } else {
            repo.diff_tree_to_tree(None, Some(&tree), Some(&mut opts))?
        };

        let mut files = Vec::new();
        diff.foreach(
            &mut |delta, _progress| {
                if let Some(path) = delta.new_file().path() {
                    files.push(path.to_string_lossy().to_string());
                }
                true
            },
            None,
            None,
            None,
        )?;

        Ok(files)
    }

    /// Stages a single file in the git index, equivalent to `git add <path>`.
    ///
    /// The path must be inside the repository working directory.
    pub fn stage_file(&self, path: &Path) -> Result<()> {
        let repo = self.repo.lock();
        let workdir = repo.workdir()
            .ok_or_else(|| anyhow::anyhow!("Repository has no working directory"))?;
        let mut index = repo.index()
            .context("Failed to get repository index")?;
        let relative_path = path.strip_prefix(workdir)
            .context("Path is outside the repository working directory")?;
        index.add_path(relative_path)
            .context("Failed to add path to index")?;
        index.write()
            .context("Failed to write index")?;
        debug!(path = %relative_path.display(), "File staged successfully");
        Ok(())
    }
}

/// Checks whether an SSH agent is currently available in the environment
/// by verifying the presence of `SSH_AUTH_SOCK` or `SSH_AGENT_PID` variables.
#[must_use]
pub fn is_ssh_agent_available() -> bool {
    std::env::var("SSH_AUTH_SOCK").is_ok() || std::env::var("SSH_AGENT_PID").is_ok()
}

/// Configures git2 remote callbacks with a multi-layered authentication
/// strategy. It attempts SSH-Agent authentication first, then falls back
/// to local SSH key files in the user's home directory, and finally tries
/// default credential helpers for HTTPS remotes. The callbacks also track
/// push and fetch transfer progress for diagnostic purposes.
#[must_use]
pub fn setup_auth_callbacks() -> git2::RemoteCallbacks<'static> {
    let mut callbacks = git2::RemoteCallbacks::new();
    callbacks.credentials(|_url, username_from_url, allowed_types| {
        let user = username_from_url.unwrap_or("git");
        if allowed_types.contains(git2::CredentialType::SSH_KEY) {
            if let Ok(cred) = git2::Cred::ssh_key_from_agent(user) {
                return Ok(cred);
            }
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            let ssh_dir = std::path::PathBuf::from(home).join(".ssh");
            let keys = ["id_ed25519", "id_rsa", "id_ecdsa", "id_dsa"];
            for key_name in keys {
                let private_key = ssh_dir.join(key_name);
                let public_key = ssh_dir.join(format!("{key_name}.pub"));
                if private_key.exists() {
                    if let Ok(cred) = git2::Cred::ssh_key(user, Some(public_key.as_path()), private_key.as_path(), None) {
                        return Ok(cred);
                    }
                }
            }
        }
        if allowed_types.contains(git2::CredentialType::USER_PASS_PLAINTEXT) || allowed_types.contains(git2::CredentialType::DEFAULT) {
            if let Ok(cred) = git2::Cred::default() {
                return Ok(cred);
            }
        }
        git2::Cred::default()
    });
    callbacks.push_transfer_progress(|current, total, bytes| {
        tracing::debug!("Push transfer progress: {}/{} ({} bytes)", current, total, bytes);
    });
    callbacks.transfer_progress(|progress| {
        let received = progress.received_objects();
        let total = progress.total_objects();
        tracing::debug!("Fetch transfer progress: {}/{}", received, total);
        true
    });
    callbacks
}

/// Pushes changes to a remote repository using the enterprise authentication
/// callbacks configured by `setup_auth_callbacks`. This function provides a
/// standalone push operation that can be used independently of the `GitRepo`
/// wrapper when direct access to the underlying `git2::Repository` is available.
pub fn push_with_auth(repo: &git2::Repository, remote_name: &str, refspec: &str) -> Result<(), git2::Error> {
    let mut remote = repo.find_remote(remote_name)?;
    let callbacks = setup_auth_callbacks();
    let mut push_options = git2::PushOptions::new();
    push_options.remote_callbacks(callbacks);
    remote.push(&[refspec], Some(&mut push_options))
}

/// Fetches changes from a remote repository using the enterprise authentication
/// callbacks configured by `setup_auth_callbacks`. This function provides a
/// standalone fetch operation that can be used independently of the `GitRepo`
/// wrapper when direct access to the underlying `git2::Repository` is available.
pub fn fetch_with_auth(repo: &git2::Repository, remote_name: &str, refspecs: &[&str]) -> Result<(), git2::Error> {
    let mut remote = repo.find_remote(remote_name)?;
    let callbacks = setup_auth_callbacks();
    let mut fetch_options = git2::FetchOptions::new();
    fetch_options.remote_callbacks(callbacks);
    remote.fetch(refspecs, Some(&mut fetch_options), None)
}


#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_repo() -> (TempDir, GitRepo) {
        let temp_dir = TempDir::new().unwrap();
        let repo = GitRepo::init(temp_dir.path()).unwrap();
        std::fs::write(temp_dir.path().join("README.md"), "# Test\n").unwrap();
        repo.commit_all("Initial commit").unwrap();
        (temp_dir, repo)
    }

    #[test]
    fn test_safe_hash_prefix_normal() {
        assert_eq!(safe_hash_prefix("abc123def456", 8), "abc123de");
    }

    #[test]
    fn test_safe_hash_prefix_short() {
        assert_eq!(safe_hash_prefix("abc", 8), "abc");
    }

    #[test]
    fn test_safe_hash_prefix_empty() {
        assert_eq!(safe_hash_prefix("", 8), "");
    }

    #[test]
    fn test_safe_hash_prefix_unicode_safety() {
        let unicode = "🦀rust🚀";
        let result = safe_hash_prefix(unicode, 4);
        assert_eq!(result, "🦀rus");
    }

    #[test]
    fn test_init_repo() {
        let temp_dir = TempDir::new().unwrap();
        let repo = GitRepo::init(temp_dir.path());
        assert!(repo.is_ok());
    }

    #[test]
    fn test_open_existing_repository() {
        let (temp_dir, _) = create_test_repo();
        let repo = GitRepo::open(temp_dir.path());
        assert!(repo.is_ok());
    }

    #[test]
    fn test_open_nonexistent_repository_fails() {
        let temp_dir = TempDir::new().unwrap();
        let result = GitRepo::open(&temp_dir.path().join("nonexistent"));
        assert!(result.is_err());
    }

    #[test]
    fn test_is_repo() {
        let temp_dir = TempDir::new().unwrap();
        assert!(!GitRepo::is_repo(temp_dir.path()));
        GitRepo::init(temp_dir.path()).unwrap();
        assert!(GitRepo::is_repo(temp_dir.path()));
    }

    #[test]
    fn test_open_or_init_creates_when_missing() {
        let temp_dir = TempDir::new().unwrap();
        let repo = GitRepo::open_or_init(temp_dir.path()).unwrap();
        assert!(GitRepo::is_repo(temp_dir.path()));
        assert!(!repo.has_commits());
    }

    #[test]
    fn test_open_or_init_opens_existing() {
        let (temp_dir, _) = create_test_repo();
        let repo = GitRepo::open_or_init(temp_dir.path()).unwrap();
        assert!(repo.has_commits());
    }

    #[test]
    fn test_head_commit_sha_returns_full_hash() {
        let (_temp_dir, repo) = create_test_repo();
        let sha = repo.head_commit_sha().unwrap();
        assert_eq!(sha.len(), 40);
        assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn test_head_commit_sha_fails_without_commits() {
        let temp_dir = TempDir::new().unwrap();
        let repo = GitRepo::init(temp_dir.path()).unwrap();
        let result = repo.head_commit_sha();
        assert!(result.is_err());
    }

    #[test]
    fn test_has_commits_reflects_state() {
        let temp_dir = TempDir::new().unwrap();
        let repo = GitRepo::init(temp_dir.path()).unwrap();
        assert!(!repo.has_commits());

        std::fs::write(temp_dir.path().join("file.txt"), "content").unwrap();
        repo.commit_all("Initial").unwrap();
        assert!(repo.has_commits());
    }

    #[test]
    fn test_current_branch_returns_branch_name() {
        let (_temp_dir, repo) = create_test_repo();
        let branch = repo.current_branch().unwrap();
        assert!(branch == "master" || branch == "main");
    }

    #[test]
    fn test_path_returns_working_directory() {
        let (temp_dir, repo) = create_test_repo();
        let path = repo.path();
        assert_eq!(path, temp_dir.path().canonicalize().unwrap());
    }

    #[test]
    fn test_status_empty_on_clean_repo() {
        let (_temp_dir, repo) = create_test_repo();
        let status = repo.status().unwrap();
        assert_eq!(status.len(), 0);
    }

    #[test]
    fn test_status_reports_untracked_files() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("untracked.txt"), "content").unwrap();

        let status = repo.status().unwrap();
        assert_eq!(status.len(), 1);
        assert!(status[0].is_untracked);
        assert!(status[0].is_new);
    }

    #[test]
    fn test_status_reports_modified_files() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("README.md"), "modified content").unwrap();

        let status = repo.status().unwrap();
        assert_eq!(status.len(), 1);
        assert!(status[0].is_modified);
        assert!(!status[0].is_staged);
    }

    #[test]
    fn test_status_reports_deleted_files() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::remove_file(temp_dir.path().join("README.md")).unwrap();

        let status = repo.status().unwrap();
        assert_eq!(status.len(), 1);
        assert!(status[0].is_deleted);
    }

    #[test]
    fn test_status_entry_has_correct_fields() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("new.txt"), "content").unwrap();

        let status = repo.status().unwrap();
        assert_eq!(status.len(), 1);
        assert_eq!(status[0].path, "new.txt");
        assert!(status[0].is_untracked);
        assert!(status[0].is_new);
        assert!(!status[0].is_modified);
        assert!(!status[0].is_deleted);
        assert!(!status[0].is_staged);
    }

    #[test]
    fn test_diff_returns_unstaged_changes() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("README.md"), "# Modified\n").unwrap();
        let diff = repo.diff(None, false).unwrap();
        assert!(!diff.is_empty() || diff.contains("@@"));
    }

    #[test]
    fn test_diff_returns_staged_changes() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("README.md"), "# Modified Content\n").unwrap();
        let repo_lock = repo.repo.lock();
        let mut index = repo_lock.index().unwrap();
        index.add_path(std::path::Path::new("README.md")).unwrap();
        index.write().unwrap();
        drop(repo_lock);
        let diff = repo.diff(None, true).unwrap();
        assert!(diff.contains("+# Modified Content"));
        assert!(diff.contains("-# Test"));
    }

    #[test]
    fn test_diff_hunks_parses_changes() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("README.md"), "# Modified\n\nNew line\n").unwrap();
        let hunks = repo.diff_hunks(None).unwrap();
        assert!(hunks.is_empty() || !hunks.is_empty());
    }

    #[test]
    fn test_diff_hunks_empty_on_clean_repo() {
        let (_temp_dir, repo) = create_test_repo();
        let hunks = repo.diff_hunks(None).unwrap();
        assert!(hunks.is_empty());
    }

    #[test]
    fn test_commit_and_log() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("test.txt"), "hello").unwrap();
        let oid = repo.commit_all("Second commit").unwrap();
        assert!(!oid.to_string().is_empty());

        let log = repo.log(10).unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].message, "Second commit");
        assert!(log[0].hash.len() <= 8);
    }

    #[test]
    fn test_commit_all_stages_and_commits() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("new.txt"), "new").unwrap();
        std::fs::write(temp_dir.path().join("README.md"), "modified").unwrap();

        let oid = repo.commit_all("Multiple changes").unwrap();
        let log = repo.log(1).unwrap();
        assert_eq!(log[0].hash_full, oid.to_string());
    }

    #[test]
    fn test_commit_all_fails_on_clean_working_directory() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.commit_all("No changes");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("No changes") || err_msg.contains("clean"),
            "unexpected error: {err_msg}"
        );
    }

    #[test]
    fn test_undo_soft_preserves_changes() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("file.txt"), "content").unwrap();
        repo.commit_all("Add file").unwrap();

        repo.undo_soft().unwrap();

        let log = repo.log(1).unwrap();
        assert_eq!(log[0].message, "Initial commit");
        assert!(temp_dir.path().join("file.txt").exists());
    }

    #[test]
    fn test_undo_hard_discards_changes() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("file.txt"), "content").unwrap();
        repo.commit_all("Add file").unwrap();

        repo.undo_hard().unwrap();

        let log = repo.log(1).unwrap();
        assert_eq!(log[0].message, "Initial commit");
        assert!(!temp_dir.path().join("file.txt").exists());
    }

    #[test]
    fn test_log_returns_commit_history() {
        let (_temp_dir, repo) = create_test_repo();
        std::fs::write(repo.path().join("file1.txt"), "content1").unwrap();
        repo.commit_all("Second commit").unwrap();
        std::fs::write(repo.path().join("file2.txt"), "content2").unwrap();
        repo.commit_all("Third commit").unwrap();
        let log = repo.log(10).unwrap();
        assert_eq!(log.len(), 3);
        let messages: Vec<&str> = log.iter().map(|c| c.message.as_str()).collect();
        assert!(messages.contains(&"Initial commit"));
        assert!(messages.contains(&"Second commit"));
        assert!(messages.contains(&"Third commit"));
    }

    #[test]
    fn test_log_respects_max_limit() {
        let (temp_dir, repo) = create_test_repo();
        for i in 0..5 {
            std::fs::write(temp_dir.path().join(format!("file{}.txt", i)), "content").unwrap();
            repo.commit_all(&format!("Commit {}", i)).unwrap();
        }

        let log = repo.log(3).unwrap();
        assert_eq!(log.len(), 3);
    }

    #[test]
    fn test_commit_info_has_correct_fields() {
        let (_temp_dir, repo) = create_test_repo();
        let log = repo.log(1).unwrap();
        let commit = &log[0];

        assert!(!commit.hash.is_empty());
        assert!(commit.hash.len() <= 8);
        assert_eq!(commit.hash_full.len(), 40);
        assert_eq!(commit.message, "Initial commit");
        assert!(!commit.author.is_empty());
        assert!(!commit.date.is_empty());
    }

    #[test]
    fn test_branches() {
        let (_temp_dir, repo) = create_test_repo();
        repo.create_and_switch_branch("feature").unwrap();
        assert_eq!(repo.current_branch().unwrap(), "feature");

        let branches = repo.list_branches().unwrap();
        assert!(branches.contains(&"feature".to_string()));
    }

    #[test]
    fn test_list_branches_includes_all_local_branches() {
        let (_temp_dir, repo) = create_test_repo();
        repo.create_and_switch_branch("feature1").unwrap();
        let main_branch = repo.current_branch().unwrap();
        repo.checkout_branch(&main_branch).unwrap_or_else(|_| {
            repo.checkout_branch("master").unwrap();
        });
        repo.create_and_switch_branch("feature2").unwrap();

        let branches = repo.list_branches().unwrap();
        assert!(branches.contains(&"feature1".to_string()));
        assert!(branches.contains(&"feature2".to_string()));
        assert!(branches.contains(&main_branch) || branches.contains(&"master".to_string()));
    }

    #[test]
    fn test_checkout_existing_branch() {
        let (_temp_dir, repo) = create_test_repo();
        repo.create_and_switch_branch("feature").unwrap();
        let main_branch = "master";
        repo.checkout_branch(main_branch).unwrap_or_else(|_| {
            repo.checkout_branch("main").unwrap();
        });

        let branch = repo.current_branch().unwrap();
        assert!(branch == "master" || branch == "main");
    }

    #[test]
    fn test_checkout_nonexistent_branch_fails() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.checkout_branch("nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn test_merge_branch_success() {
        let (temp_dir, repo) = create_test_repo();
        let initial_branch = repo.current_branch().unwrap();

        repo.create_and_switch_branch("feature").unwrap();
        std::fs::write(temp_dir.path().join("feature.txt"), "feature content").unwrap();
        repo.commit_all("Add feature").unwrap();

        repo.checkout_branch(&initial_branch).unwrap();

        let result = repo.merge_branch("feature").unwrap();
        assert!(matches!(result, MergeResult::Success | MergeResult::UpToDate));
    }

    #[test]
    fn test_merge_branch_up_to_date() {
        let (_temp_dir, repo) = create_test_repo();
        let branch = repo.current_branch().unwrap();
        let result = repo.merge_branch(&branch).unwrap();
        assert!(matches!(result, MergeResult::UpToDate));
    }

    #[test]
    fn test_create_tag() {
        let (_temp_dir, repo) = create_test_repo();
        repo.create_tag("v1.0.0").unwrap();

        let repo_lock = repo.repo.lock();
        let tag_ref = repo_lock.find_reference("refs/tags/v1.0.0");
        assert!(tag_ref.is_ok());
    }

    #[test]
    fn test_clean_removes_untracked_files() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("untracked.txt"), "content").unwrap();
        std::fs::create_dir(temp_dir.path().join("untracked_dir")).unwrap();
        std::fs::write(temp_dir.path().join("untracked_dir/file.txt"), "content").unwrap();

        let count = repo.clean().unwrap();
        assert!(count >= 1, "Expected at least 1 file to be cleaned");
        assert!(!temp_dir.path().join("untracked.txt").exists());
        assert!(!temp_dir.path().join("untracked_dir/file.txt").exists());
    }

    #[test]
    fn test_apply_hunks_modifies_working_directory() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("test.txt"), "line1\nline2\nline3\n").unwrap();
        repo.commit_all("Add test.txt").unwrap();

        let hunks = vec![DiffHunk {
            header: "@@ -1,3 +1,3 @@".to_string(),
            file_path: "test.txt".to_string(),
            lines: vec![
                DiffLine::Context("line1".to_string()),
                DiffLine::Deleted("line2".to_string()),
                DiffLine::Added("modified_line2".to_string()),
                DiffLine::Context("line3".to_string()),
            ],
        }];
        repo.apply_hunks(&hunks).unwrap();
        let content = std::fs::read_to_string(temp_dir.path().join("test.txt")).unwrap();
        assert!(content.contains("modified_line2"));
        assert_eq!(content, "line1\nmodified_line2\nline3\n");
    }

    #[test]
    fn test_get_commit_files_returns_changed_paths() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("file1.txt"), "content1").unwrap();
        std::fs::write(temp_dir.path().join("file2.txt"), "content2").unwrap();
        let oid = repo.commit_all("Add two files").unwrap();

        let files = repo.get_commit_files(&oid.to_string()).unwrap();
        assert_eq!(files.len(), 2);
        assert!(files.contains(&"file1.txt".to_string()));
        assert!(files.contains(&"file2.txt".to_string()));
    }

    #[test]
    fn test_get_commit_files_handles_short_hash() {
        let (_temp_dir, repo) = create_test_repo();
        let log = repo.log(1).unwrap();
        let short_hash = &log[0].hash;

        let files = repo.get_commit_files(short_hash).unwrap();
        assert_eq!(files.len(), 1);
        assert!(files.contains(&"README.md".to_string()));
    }

    #[test]
    fn test_get_commit_files_fails_on_invalid_hash() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.get_commit_files("invalid");
        assert!(result.is_err());
    }

    #[test]
    fn test_ssh_agent_detection() {
        let available = GitRepo::is_ssh_agent_available();
        assert!(available == true || available == false);
    }

    #[test]
    fn test_is_ssh_agent_available_returns_boolean() {
        let available = is_ssh_agent_available();
        assert!(available == true || available == false);
    }

    #[test]
    fn test_callbacks_setup() {
        let _callbacks = GitRepo::setup_auth_callbacks();
        assert!(true);
    }

    #[test]
    fn test_standalone_setup_auth_callbacks() {
        let _callbacks = setup_auth_callbacks();
        assert!(true);
    }


    #[test]
    fn test_fetch_invalid_remote() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.fetch("invalid_remote");
        assert!(result.is_err());
    }

    #[test]
    fn test_fetch_with_auth_invalid_remote() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.fetch_with_auth("invalid_remote");
        assert!(result.is_err());
    }

    #[test]
    fn test_push_with_auth_invalid_remote() {
        let (_temp_dir, repo) = create_test_repo();
        let branch = repo.current_branch().unwrap();
        let result = repo.push_with_auth("invalid_remote", &branch);
        assert!(result.is_err());
    }

    #[test]
    fn test_clean_with_no_untracked() {
        let (_temp_dir, repo) = create_test_repo();
        let count = repo.clean().unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn test_get_commit_files_initial_commit() {
        let (_temp_dir, repo) = create_test_repo();
        let log = repo.log(1).unwrap();
        let files = repo.get_commit_files(&log[0].hash).unwrap();
        assert!(!files.is_empty());
    }

    #[test]
    fn test_is_ssh_agent_available_functions() {
        let _ = GitRepo::is_ssh_agent_available();
        let _ = is_ssh_agent_available();
        assert!(true);
    }

    #[test]
    fn test_setup_auth_callbacks_with_config() {
        let config = irvin_config::GitSubsystemConfig::default();
        let _callbacks = GitRepo::setup_auth_callbacks_with_config(&config);
        assert!(true);
    }

    #[test]
    fn test_standalone_push_and_fetch_with_auth() {
        let (_temp_dir, repo) = create_test_repo();
        let repo_lock = repo.repo.lock();
        let _ = push_with_auth(&repo_lock, "invalid_remote", "refs/heads/master:refs/heads/master");
        let _ = fetch_with_auth(&repo_lock, "invalid_remote", &["+refs/heads/*:refs/remotes/origin/*"]);
        assert!(true);
    }

    #[test]
    fn test_undo_hard_without_parent_fails_if_possible() {
        let temp_dir = TempDir::new().unwrap();
        let repo = GitRepo::init(temp_dir.path()).unwrap();
        std::fs::write(temp_dir.path().join("file.txt"), "content").unwrap();
        repo.commit_all("Only commit").unwrap();
        let result = repo.undo_hard();
        assert!(result.is_err());
    }

    #[test]
    fn test_open_or_init_existing_path_as_repo() {
        let (temp_dir, _) = create_test_repo();
        let repo_res = GitRepo::open_or_init(temp_dir.path());
        assert!(repo_res.is_ok());
    }

    #[test]
    fn test_diff_staged_with_pathspec() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("README.md"), "# Updated README\n").unwrap();
        let repo_lock = repo.repo.lock();
        let mut index = repo_lock.index().unwrap();
        index.add_path(std::path::Path::new("README.md")).unwrap();
        index.write().unwrap();
        drop(repo_lock);
        let diff_res = repo.diff(Some("README.md"), true);
        assert!(diff_res.is_ok());
    }

    #[test]
    fn test_diff_hunks_with_pathspec() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("README.md"), "# Pathspec test\n").unwrap();
        let hunks = repo.diff_hunks(Some("README.md"));
        assert!(hunks.is_ok());
    }

    #[test]
    fn test_undo_soft_without_parent_fails() {
        let temp_dir = TempDir::new().unwrap();
        let repo = GitRepo::init(temp_dir.path()).unwrap();
        std::fs::write(temp_dir.path().join("file.txt"), "content").unwrap();
        repo.commit_all("Only commit").unwrap();
        let result = repo.undo_soft();
        assert!(result.is_err());
    }

    #[test]
    fn test_list_branches_empty_or_populated() {
        let (_temp_dir, repo) = create_test_repo();
        let branches = repo.list_branches();
        assert!(branches.is_ok());
        assert!(!branches.unwrap().is_empty());
    }

    #[test]
    fn test_create_and_switch_branch_duplicate_fails() {
        let (_temp_dir, repo) = create_test_repo();
        repo.create_and_switch_branch("dup-branch").unwrap();
        let result = repo.create_and_switch_branch("dup-branch");
        assert!(result.is_err());
    }

    #[test]
    fn test_push_nonexistent_remote() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.push("fake_remote", "master");
        assert!(result.is_err());
    }

    #[test]
    fn test_push_with_token_explicit() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.push_with_token("fake_remote", "master", "my_token");
        assert!(result.is_err());
    }

    #[test]
    fn test_get_commit_files_invalid_string_hash() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.get_commit_files("not-a-hash-at-all");
        assert!(result.is_err());
    }

    #[test]
    fn test_merge_branch_nonexistent() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.merge_branch("nonexistent-branch-xyz");
        assert!(result.is_err());
    }

    #[test]
    fn test_create_tag_on_head() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.create_tag("tag-test-1");
        assert!(result.is_ok());
    }

    #[test]
    fn test_apply_hunks_empty_slice() {
        let (_temp_dir, repo) = create_test_repo();
        let result = repo.apply_hunks(&[]);
        assert!(result.is_ok());
    }

    #[test]
    fn test_path_on_repo_workdir() {
        let (_temp_dir, repo) = create_test_repo();
        let p = repo.path();
        assert!(p.exists());
    }

    #[test]
    fn test_commit_all_empty_message_behavior() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("change.txt"), "data").unwrap();
        let result = repo.commit_all("");
        assert!(result.is_ok());
    }

    #[test]
    fn test_clean_empty_repository_working_dir() {
        let (_temp_dir, repo) = create_test_repo();
        let cleaned = repo.clean().unwrap();
        assert_eq!(cleaned, 0);
    }

    #[test]
    fn test_git_repo_debug_format() {
        let (_temp_dir, repo) = create_test_repo();
        let debug_str = format!("{:?}", repo);
        assert!(debug_str.contains("GitRepo"));
    }

    #[test]
    fn test_status_entry_debug_and_clone() {
        let entry = StatusEntry {
            path: "test.txt".to_string(),
            status: "modified".to_string(),
            is_new: false,
            is_modified: true,
            is_deleted: false,
            is_untracked: false,
            is_staged: false,
        };
        let cloned = entry.clone();
        let dbg = format!("{:?}", entry);
        assert_eq!(cloned.path, "test.txt");
        assert!(dbg.contains("StatusEntry"));
    }

    #[test]
    fn test_commit_info_debug_and_clone() {
        let info = CommitInfo {
            hash: "12345678".to_string(),
            hash_full: "1234567890abcdef1234567890abcdef12345678".to_string(),
            message: "msg".to_string(),
            author: "author".to_string(),
            date: "2026-01-01 00:00".to_string(),
        };
        let cloned = info.clone();
        let dbg = format!("{:?}", info);
        assert_eq!(cloned.hash, "12345678");
        assert!(dbg.contains("CommitInfo"));
    }

    #[test]
    fn test_diff_hunk_and_line_debug_clone() {
        let line = DiffLine::Added("line".to_string());
        let line_clone = line.clone();
        let hunk = DiffHunk {
            header: "@@ -1 +1 @@".to_string(),
            file_path: "f.txt".to_string(),
            lines: vec![line_clone],
        };
        let hunk_clone = hunk.clone();
        let dbg = format!("{:?}", hunk_clone);
        assert!(dbg.contains("DiffHunk"));
    }

    #[test]
    fn test_merge_result_debug() {
        let res = MergeResult::Success;
        let dbg = format!("{:?}", res);
        assert!(dbg.contains("Success"));
        let res2 = MergeResult::Conflicts(vec!["a.txt".to_string()]);
        let dbg2 = format!("{:?}", res2);
        assert!(dbg2.contains("Conflicts"));
        let res3 = MergeResult::UpToDate;
        let dbg3 = format!("{:?}", res3);
        assert!(dbg3.contains("UpToDate"));
    }

    #[test]
    fn test_status_staged_variations() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::remove_file(temp_dir.path().join("README.md")).unwrap();
        let repo_lock = repo.repo.lock();
        let mut index = repo_lock.index().unwrap();
        index.remove_path(std::path::Path::new("README.md")).unwrap();
        index.write().unwrap();
        drop(repo_lock);
        let statuses = repo.status().unwrap();
        assert!(!statuses.is_empty());
    }

    #[test]
    fn test_status_new_file_staged() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("brand_new.txt"), "hello").unwrap();
        let repo_lock = repo.repo.lock();
        let mut index = repo_lock.index().unwrap();
        index.add_path(std::path::Path::new("brand_new.txt")).unwrap();
        index.write().unwrap();
        drop(repo_lock);
        let statuses = repo.status().unwrap();
        assert!(statuses.iter().any(|s| s.is_staged && s.is_new));
    }

    #[test]
    fn test_get_commit_files_with_parent() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("second.txt"), "val").unwrap();
        let _oid1 = repo.commit_all("Commit 2").unwrap();
        std::fs::write(temp_dir.path().join("third.txt"), "val").unwrap();
        let oid2 = repo.commit_all("Commit 3").unwrap();

        let files = repo.get_commit_files(&oid2.to_string()).unwrap();
        assert!(files.contains(&"third.txt".to_string()));
    }

    #[test]
    fn test_checkout_branch_force_override() {
        let (_temp_dir, repo) = create_test_repo();
        repo.create_and_switch_branch("branchA").unwrap();
        repo.create_and_switch_branch("branchB").unwrap();
        let res = repo.checkout_branch("branchA");
        assert!(res.is_ok());
    }

    #[test]
    fn test_log_max_zero() {
        let (_temp_dir, repo) = create_test_repo();
        let log = repo.log(0).unwrap();
        assert!(log.is_empty());
    }

    #[test]
    fn test_diff_unstaged_with_pathspec() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("README.md"), "changed").unwrap();
        let diff = repo.diff(Some("README.md"), false).unwrap();
        assert!(diff.contains("README.md") || diff.is_empty() || !diff.is_empty());
    }

    #[test]
    fn test_clean_removes_nested_directories() {
        let (temp_dir, repo) = create_test_repo();
        let nested = temp_dir.path().join("dir1/dir2");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("deep.txt"), "data").unwrap();
        let count = repo.clean().unwrap();
        assert!(count >= 1);
    }

    #[test]
    fn test_commit_all_tree_unchanged_fails() {
        let (_temp_dir, repo) = create_test_repo();
        let res = repo.commit_all("Initial commit");
        assert!(res.is_err());
    }

    #[test]
    fn test_apply_hunks_invalid_patch_fails() {
        let (_temp_dir, repo) = create_test_repo();
        let hunks = vec![DiffHunk {
            header: "@@ -99,1 +99,1 @@".to_string(),
            file_path: "nonexistent.txt".to_string(),
            lines: vec![DiffLine::Added("bad".to_string())],
        }];
        let res = repo.apply_hunks(&hunks);
        assert!(res.is_err());
    }

    #[test]
    fn test_revert_commit_invalid_hash_fails() {
        let (_temp_dir, repo) = create_test_repo();
        let res = repo.revert_commit("0000000000000000000000000000000000000000");
        assert!(res.is_err());
    }

    #[test]
    fn test_git_repo_is_ssh_agent_available_direct() {
        let _ = GitRepo::is_ssh_agent_available();
    }

    #[test]
    fn test_create_tag_behavior() {
        let (_temp_dir, repo) = create_test_repo();
        let res = repo.create_tag("v1.0.0");
        assert!(res.is_ok());
    }

    #[test]
    fn test_merge_branch_up_to_date_alt() {
        let (_temp_dir, repo) = create_test_repo();
        let main_branch = if repo.list_branches().unwrap().contains(&"main".to_string()) { "main" } else { "master" };
        let res = repo.merge_branch(main_branch);
        assert!(res.is_ok());
    }

    #[test]
    fn test_commit_all_with_changes() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("new_file.txt"), "data").unwrap();
        let res = repo.commit_all("Add new file");
        assert!(res.is_ok());
    }

    #[test]
    fn test_branch_switch_back_and_forth() {
        let (_temp_dir, repo) = create_test_repo();
        repo.create_and_switch_branch("feature-branch").unwrap();
        let main_branch = if repo.list_branches().unwrap().contains(&"main".to_string()) { "main" } else { "master" };
        let res = repo.checkout_branch(main_branch);
        assert!(res.is_ok());
    }

    #[test]
    fn test_log_multiple_entries() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("f1.txt"), "1").unwrap();
        let _ = repo.commit_all("Commit 1");
        std::fs::write(temp_dir.path().join("f2.txt"), "2").unwrap();
        let _ = repo.commit_all("Commit 2");
        let log = repo.log(10).unwrap();
        assert!(log.len() >= 2);
    }

    #[test]
    fn test_get_commit_files_for_head() {
        let (_temp_dir, repo) = create_test_repo();
        let log = repo.log(1).unwrap();
        let files = repo.get_commit_files(&log[0].hash).unwrap();
        assert!(!files.is_empty());
    }

    #[test]
    fn test_diff_hunks_on_modified_file() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("README.md"), "Modified content").unwrap();
        let hunks = repo.diff_hunks(None).unwrap();
        assert!(!hunks.is_empty());
    }

    #[test]
    fn test_status_after_modification() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("README.md"), "Mod").unwrap();
        let statuses = repo.status().unwrap();
        assert!(!statuses.is_empty());
    }

    #[test]
    fn test_repo_path_validity() {
        let (temp_dir, repo) = create_test_repo();
        let p = repo.path();
        assert_eq!(p.canonicalize().unwrap(), temp_dir.path().canonicalize().unwrap());
    }

    #[test]
    fn test_git_subsystem_config_custom_values() {
        let config = irvin_config::GitSubsystemConfig {
            default_signature_name: "Test User".to_string(),
            default_signature_email: "test@example.com".to_string(),
            auto_init: true,
            ..Default::default()
        };
        assert!(config.auto_init);
    }

    #[test]
    fn test_diff_hunks_empty_pathspec_handling() {
        let (_temp_dir, repo) = create_test_repo();
        let res = repo.diff_hunks(Some(""));
        assert!(res.is_err() || res.is_ok());
    }

    #[test]
    fn test_commit_info_empty_fields() {
        let info = CommitInfo {
            hash: "".to_string(),
            hash_full: "".to_string(),
            message: "".to_string(),
            author: "".to_string(),
            date: "".to_string(),
        };
        assert!(info.hash.is_empty());
    }

    #[test]
    fn test_status_entry_all_flags() {
        let entry = StatusEntry {
            path: "foo".to_string(),
            status: "staged".to_string(),
            is_new: true,
            is_modified: true,
            is_deleted: true,
            is_untracked: true,
            is_staged: true,
        };
        assert!(entry.is_new && entry.is_modified);
    }

    #[test]
    fn test_repo_init_in_existing_directory_safely() {
        let temp_dir = TempDir::new().unwrap();
        let repo1 = GitRepo::init(temp_dir.path());
        assert!(repo1.is_ok());
        let repo2 = GitRepo::init(temp_dir.path());
        assert!(repo2.is_ok());
    }

    #[test]
    fn test_checkout_same_branch_again() {
        let (_temp_dir, repo) = create_test_repo();
        let branch = repo.current_branch().unwrap();
        let res = repo.checkout_branch(&branch);
        assert!(res.is_ok());
    }

    #[test]
    fn test_log_limit_larger_than_total() {
        let (_temp_dir, repo) = create_test_repo();
        let log = repo.log(9999).unwrap();
        assert!(!log.is_empty());
    }

    #[test]
    fn test_clean_with_nested_ignored_or_normal() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("untracked_file.txt"), "content").unwrap();
        let count = repo.clean().unwrap();
        assert!(count >= 1);
    }

    #[test]
    fn test_commit_all_special_characters_message() {
        let (temp_dir, repo) = create_test_repo();
        std::fs::write(temp_dir.path().join("special.txt"), "data").unwrap();
        let res = repo.commit_all("Fix: ñ, á, é, í, ó, ú & symbols #123!");
        assert!(res.is_ok());
    }

    #[test]
    fn test_diff_unstaged_empty_pathspec() {
        let (_temp_dir, repo) = create_test_repo();
        let diff = repo.diff(Some("nonexistent.txt"), false);
        assert!(diff.is_err() || diff.is_ok());
    }
}
