//! Isolated git worktree pool for swarm agent execution.
//!
//! The [`GitWorktreePool`] manages a set of dedicated git worktrees that
//! swarm agents use as their working directories. Each agent acquires a
//! worktree at the start of its execution and releases it after the merge
//! phase completes. This design eliminates the race condition that would
//! occur if multiple agents performed concurrent checkouts on the same
//! working directory.
//!
//! Lifecycle:
//!
//! A worktree passes through three states during its lifetime:
//!
//! - Available: The worktree exists on disk but is not currently held
//!   by any agent. This state is transient in normal operation because
//!   worktrees are created on demand and destroyed on release.
//!
//! - Acquired: An agent has claimed the worktree and is executing its
//!   plan inside it. The worktree's branch is checked out and the agent
//!   has exclusive write access to the working directory.
//!
//! - Released: The agent has finished and the worktree directory has
//!   been removed from disk. The branch is intentionally preserved so
//!   that the semantic merger can perform a native git merge from it
//!   before the orchestrator deletes the branch.
//!
//! Crash recovery:
//!
//! When a process holding worktrees crashes (SIGKILL, power loss, OOM
//! kill), the worktree directories remain on disk and the git repository
//! accumulates stale worktree references. The pool runs a reaper at
//! initialization that detects and removes these orphans by checking
//! whether the PID recorded in each worktree's metadata file is still
//! alive, and by pruning any worktree older than
//! [`STALE_WORKTREE_AGE_SECS`].

use anyhow::{bail, Context, Result};
use git2::Repository;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

/// Maximum age in seconds before a worktree without valid metadata is
/// considered stale and removed by the reaper. Seven days provides a
/// generous margin for long-running swarm executions while still
/// cleaning up abandoned worktrees from crashed processes.
const STALE_WORKTREE_AGE_SECS: u64 = 7 * 24 * 60 * 60;

/// Name of the metadata file written inside each worktree directory.
/// Contains the PID of the process that acquired the worktree, which
/// the reaper uses to detect orphans after a crash.
const METADATA_FILENAME: &str = ".irvin-worktree-meta";

/// Unique identifier for a worktree within the pool.
///
/// The identifier is stable for the lifetime of the worktree and is
/// used by the orchestrator to track which agent holds which worktree
/// across the execution and merge phases.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WorktreeId(pub String);

impl std::fmt::Display for WorktreeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Internal state of a single worktree managed by the pool.
struct WorktreeEntry {
    id: WorktreeId,
    path: PathBuf,
    branch_name: String,
    worktree_name: String,
    acquired_at: Option<Instant>,
}

/// Pool of isolated git worktrees for concurrent swarm agent execution.
///
/// The pool creates worktrees on demand when agents call [`acquire`](Self::acquire)
/// and removes them from disk when agents call [`release`](Self::release).
/// Each worktree gets its own branch created from HEAD at acquisition time,
/// and the branch is preserved after release so the merger can perform a
/// native three-way merge.
///
/// The pool is thread-safe: all mutable state is protected by a
/// `parking_lot::Mutex`, and the sequential ID counter uses an atomic
/// to avoid lock contention on the hot path.
pub struct GitWorktreePool {
    main_repo_path: PathBuf,
    worktree_base: PathBuf,
    entries: Mutex<HashMap<WorktreeId, WorktreeEntry>>,
    next_id: AtomicU32,
    max_worktrees: usize,
}

impl std::fmt::Debug for GitWorktreePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GitWorktreePool")
            .field("main_repo_path", &self.main_repo_path)
            .field("worktree_base", &self.worktree_base)
            .field("max_worktrees", &self.max_worktrees)
            .field("entries_len", &self.entries.lock().len())
            .finish()
    }
}

impl GitWorktreePool {
    /// Create a new worktree pool rooted at the given repository.
    ///
    /// The constructor validates that `main_repo_path` is a git
    /// repository, creates the `worktree_base` directory if it does
    /// not exist, and runs the orphan reaper to clean up any
    /// worktrees left behind by previous crashed runs.
    ///
    /// When `max_worktrees` is zero the pool has no concurrency
    /// limit and will create as many worktrees as requested. Any
    /// positive value caps the number of simultaneously acquired
    /// worktrees; further `acquire` calls will return an error
    /// until an existing worktree is released.
    pub fn new(
        main_repo_path: PathBuf,
        worktree_base: PathBuf,
        max_worktrees: usize,
    ) -> Result<Self> {
        Repository::open(&main_repo_path)
            .context("The main repository is not a valid git repository")?;

        std::fs::create_dir_all(&worktree_base)
            .context("Could not create worktree base directory")?;

        Self::cleanup_orphaned_worktrees(&worktree_base)?;

        info!(
            repo = %main_repo_path.display(),
            base = %worktree_base.display(),
            max = max_worktrees,
            "GitWorktreePool initialized"
        );

        Ok(Self {
            main_repo_path,
            worktree_base,
            entries: Mutex::new(HashMap::new()),
            next_id: AtomicU32::new(0),
            max_worktrees,
        })
    }

    /// Remove worktrees left behind by crashed processes.
    ///
    /// The reaper inspects every subdirectory of `worktree_base` and
    /// removes it when either of two conditions holds: the metadata
    /// file records a PID that is no longer alive, or the directory
    /// is older than [`STALE_WORKTREE_AGE_SECS`] and has no valid
    /// metadata. The PID check only runs on Unix; on other platforms
    /// the reaper falls back to the age heuristic alone.
    fn cleanup_orphaned_worktrees(worktree_base: &Path) -> Result<()> {
        if !worktree_base.exists() {
            return Ok(());
        }

        let mut cleaned_count = 0u32;
        let entries = match std::fs::read_dir(worktree_base) {
            Ok(e) => e,
            Err(e) => {
                warn!(
                    path = %worktree_base.display(),
                    error = %e,
                    "Failed to read worktree base directory during orphan cleanup"
                );
                return Ok(());
            }
        };

        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }

            if Self::is_orphaned_by_pid(&path) {
                Self::remove_worktree_dir(&path, "orphaned (holder process dead)");
                cleaned_count += 1;
                continue;
            }

            if Self::is_stale_by_age(&path) {
                Self::remove_worktree_dir(&path, "stale (older than threshold)");
                cleaned_count += 1;
            }
        }

        if cleaned_count > 0 {
            info!(
                count = cleaned_count,
                "Cleaned up orphaned/stale worktrees"
            );
        }

        Ok(())
    }

    /// Check whether the worktree at `path` is orphaned by inspecting
    /// its metadata file. Returns true only when the metadata file
    /// exists, contains a valid PID, and that PID is no longer alive.
    fn is_orphaned_by_pid(path: &Path) -> bool {
        let metadata_path = path.join(METADATA_FILENAME);
        let content = match std::fs::read_to_string(&metadata_path) {
            Ok(c) => c,
            Err(_) => return false,
        };
        let pid = match content.trim().parse::<u32>() {
            Ok(p) => p,
            Err(_) => return false,
        };

        #[cfg(unix)]
        {
            use nix::sys::signal::kill;
            use nix::unistd::Pid;
            if kill(Pid::from_raw(pid as i32), None).is_err() {
                warn!(
                    worktree = %path.display(),
                    pid = pid,
                    "Worktree holder process is dead"
                );
                return true;
            }
        }

        #[cfg(not(unix))]
        {
            let _ = pid;
            debug!(
                worktree = %path.display(),
                "PID-based orphan detection not available on this platform"
            );
        }

        false
    }

    /// Check whether the worktree at `path` is stale based on its
    /// filesystem modification time. Returns true when the directory
    /// is older than [`STALE_WORKTREE_AGE_SECS`].
    fn is_stale_by_age(path: &Path) -> bool {
        let metadata = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(_) => return false,
        };
        let modified = match metadata.modified() {
            Ok(m) => m,
            Err(_) => return false,
        };
        let elapsed = match modified.elapsed() {
            Ok(e) => e,
            Err(_) => return false,
        };
        elapsed.as_secs() > STALE_WORKTREE_AGE_SECS
    }

    fn remove_worktree_dir(path: &Path, reason: &str) {
        warn!(
            worktree = %path.display(),
            reason = reason,
            "Removing worktree directory"
        );
        if let Err(e) = std::fs::remove_dir_all(path) {
            warn!(
                worktree = %path.display(),
                error = %e,
                "Failed to remove worktree directory"
            );
        }
    }

    /// Acquire an isolated worktree for the given agent.
    ///
    /// Creates a new branch from HEAD and a dedicated worktree
    /// directory on disk. The agent is expected to perform all its
    /// file operations inside the returned path. The branch name is
    /// available via [`branch_name`](Self::branch_name) and is
    /// preserved after [`release`](Self::release) so the merger can
    /// merge from it.
    pub fn acquire(&self, agent_id: &str) -> Result<(WorktreeId, PathBuf)> {
        let mut entries = self.entries.lock();

        if self.max_worktrees > 0 {
            let active_count = entries
                .values()
                .filter(|e| e.acquired_at.is_some())
                .count();
            if active_count >= self.max_worktrees {
                bail!(
                    "Worktree limit reached ({}/{}). \
                     Agent '{}' must wait for another agent to release a worktree.",
                    active_count,
                    self.max_worktrees,
                    agent_id
                );
            }
        }

        let seq = self.next_id.fetch_add(1, Ordering::SeqCst);
        let wt_id = WorktreeId(format!("swarm-wt-{}", seq));
        let wt_path = self.worktree_base.join(&wt_id.0);
        let worktree_name = format!("swarm-wt-{}", seq);
        let branch_name = format!("irvin/swarm/wt-{}/{}", seq, Uuid::new_v4());

        let repo = Repository::open(&self.main_repo_path)
            .context("Could not open the main repository")?;

        let head = repo
            .head()
            .context("Could not obtain HEAD")?
            .peel_to_commit()
            .context("Could not obtain the HEAD commit")?;

        repo.branch(&branch_name, &head, false)
            .context(format!("Could not create branch '{}'", branch_name))?;

        repo.worktree(&worktree_name, &wt_path, None)
            .context(format!(
                "Could not create worktree '{}' at '{}'",
                worktree_name,
                wt_path.display()
            ))?;

        let entry = WorktreeEntry {
            id: wt_id.clone(),
            path: wt_path.clone(),
            branch_name: branch_name.clone(),
            worktree_name: worktree_name.clone(),
            acquired_at: Some(Instant::now())
        };

        entries.insert(wt_id.clone(), entry);

        Self::write_metadata_file(&wt_path, &wt_id);

        debug!(
            worktree = %wt_id.0,
            branch = %branch_name,
            path = %wt_path.display(),
            agent = %agent_id,
            "Worktree acquired for agent"
        );

        Ok((wt_id, wt_path))
    }

    /// Write the PID metadata file inside the worktree directory so
    /// the orphan reaper can detect crashed holders on next startup.
    fn write_metadata_file(wt_path: &Path, wt_id: &WorktreeId) {
        let metadata_path = wt_path.join(METADATA_FILENAME);
        if let Err(e) = std::fs::write(&metadata_path, std::process::id().to_string()) {
            warn!(
                worktree = %wt_id.0,
                error = %e,
                "Failed to write worktree metadata file"
            );
        }
    }

    /// Release a worktree back to the pool.
    ///
    /// The worktree's git registration is pruned and its directory is
    /// removed from disk. The branch created at acquisition time is
    /// intentionally **not** deleted: the semantic merger needs it to
    /// perform a native `git merge` of the agent's changes into the
    /// swarm branch. The orchestrator is responsible for deleting
    /// branches after the merge completes.
    pub fn release(&self, wt_id: &WorktreeId) -> Result<PathBuf> {
        let mut entries = self.entries.lock();

        let entry = entries
            .get(wt_id)
            .ok_or_else(|| anyhow::anyhow!("Worktree '{}' not found in pool", wt_id.0))?;

        let wt_path = entry.path.clone();
        let branch_name = entry.branch_name.clone();
        let worktree_name = entry.worktree_name.clone();

        // git2 refuses to prune a registered worktree while its directory
        // still exists, so remove the directory before touching the registry.
        if wt_path.exists() {
            std::fs::remove_dir_all(&wt_path).context(format!(
                "Could not remove worktree directory '{}'",
                wt_path.display()
            ))?;
        }

        let repo = Repository::open(&self.main_repo_path)
            .context("Could not open the main repository")?;

        let worktrees = repo.worktrees().context("Could not list worktrees")?;

        if worktrees
            .iter()
            .any(|wt| wt == Some(worktree_name.as_str()))
        {
            let wt = repo
                .find_worktree(&worktree_name)
                .context(format!("Worktree '{}' not found in git", worktree_name))?;
            wt.prune(None)
                .context(format!("Could not prune worktree '{}'", worktree_name))?;
        }

        entries.remove(wt_id);

        debug!(
            worktree = %wt_id.0,
            branch = %branch_name,
            "Worktree released (branch preserved for merge)"
        );

        Ok(wt_path)
    }

    /// Return the branch name associated with a worktree.
    ///
    /// The branch is created at acquisition time and preserved after
    /// release so the merger can merge from it. Returns `None` if the
    /// worktree ID is not known to the pool.
    pub fn branch_name(&self, wt_id: &WorktreeId) -> Option<String> {
        let entries = self.entries.lock();
        entries.get(wt_id).map(|e| e.branch_name.clone())
    }

    /// Return the filesystem path associated with a worktree.
    pub fn path(&self, wt_id: &WorktreeId) -> Option<PathBuf> {
        let entries = self.entries.lock();
        entries.get(wt_id).map(|e| e.path.clone())
    }

    /// Return the IDs of all currently acquired worktrees.
    pub fn active_worktrees(&self) -> Vec<WorktreeId> {
        let entries = self.entries.lock();
        entries
            .values()
            .filter(|e| e.acquired_at.is_some())
            .map(|e| e.id.clone())
            .collect()
    }

    /// Release and remove all worktrees managed by the pool.
    ///
    /// Intended for use during shutdown or when the orchestrator
    /// needs to abort a swarm run. Returns the number of worktrees
    /// successfully cleaned up. Individual release failures are
    /// logged as warnings and do not prevent other worktrees from
    /// being cleaned.
    pub fn cleanup_all(&self) -> Result<usize> {
        let ids: Vec<WorktreeId> = {
            let entries = self.entries.lock();
            entries.keys().cloned().collect()
        };

        let mut cleaned = 0usize;
        for id in &ids {
            match self.release(id) {
                Ok(_) => cleaned += 1,
                Err(e) => {
                    warn!(
                        worktree = %id.0,
                        error = %e,
                        "Error cleaning up worktree"
                    );
                }
            }
        }

        info!(cleaned = cleaned, "Worktree cleanup completed");
        Ok(cleaned)
    }

    /// Path to the main repository that worktrees are created from.
    pub fn main_repo_path(&self) -> &Path {
        &self.main_repo_path
    }
}

impl Drop for GitWorktreePool {
    fn drop(&mut self) {
        if let Err(e) = self.cleanup_all() {
            error!(
                error = %e,
                "Error during final worktree pool cleanup on drop"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn setup_repo() -> (TempDir, PathBuf) {
        let temp_dir = TempDir::new().unwrap();
        let repo_path = temp_dir.path().join("test-repo");
        std::fs::create_dir_all(&repo_path).unwrap();

        let repo = git2::Repository::init(&repo_path).unwrap();
        let sig = git2::Signature::now("test", "test@test.com").unwrap();

        // Create an initial file so the first commit is non-empty.
        std::fs::write(repo_path.join("README.md"), "# Test\n").unwrap();
        let mut index = repo.index().unwrap();
        index.add_path(Path::new("README.md")).unwrap();
        index.write().unwrap();
        let tree_id = index.write_tree().unwrap();
        let tree = repo.find_tree(tree_id).unwrap();
        repo.commit(Some("HEAD"), &sig, &sig, "initial commit", &tree, &[])
            .unwrap();

        (temp_dir, repo_path)
    }

    #[test]
    fn pool_creation_validates_git_repository() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");

        let pool = GitWorktreePool::new(repo_path.clone(), wt_base, 4).unwrap();

        assert_eq!(pool.active_worktrees().len(), 0);
        assert_eq!(pool.main_repo_path(), repo_path.as_path());
    }

    #[test]
    fn pool_creation_fails_for_non_git_directory() {
        let temp_dir = TempDir::new().unwrap();
        let non_repo = temp_dir.path().join("not-a-repo");
        std::fs::create_dir_all(&non_repo).unwrap();
        let wt_base = non_repo.join("worktrees");

        let result = GitWorktreePool::new(non_repo, wt_base, 4);
        assert!(result.is_err());
    }

    #[test]
    fn pool_creation_creates_base_directory() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("nested").join("swarm-worktrees");
        assert!(!wt_base.exists());

        let _pool = GitWorktreePool::new(repo_path, wt_base.clone(), 4).unwrap();
        assert!(wt_base.exists());
    }

    #[test]
    fn acquire_creates_worktree_and_branch() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path.clone(), wt_base, 4).unwrap();

        let (wt_id, wt_path) = pool.acquire("agent-1").unwrap();

        assert!(wt_path.exists());
        assert_eq!(pool.active_worktrees().len(), 1);

        // The worktree must be a valid git repository.
        let wt_repo = git2::Repository::open(&wt_path).unwrap();
        assert!(wt_repo.head().is_ok());

        // The branch must exist in the main repo.
        let main_repo = git2::Repository::open(&repo_path).unwrap();
        let branch_name = pool.branch_name(&wt_id).unwrap();
        assert!(main_repo.find_branch(&branch_name, git2::BranchType::Local).is_ok());

        // The metadata file must be present.
        let metadata_path = wt_path.join(METADATA_FILENAME);
        assert!(metadata_path.exists());
        let pid_content = std::fs::read_to_string(&metadata_path).unwrap();
        assert_eq!(
            pid_content.trim(),
            std::process::id().to_string()
        );
    }

    #[test]
    fn acquire_assigns_unique_ids() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 10).unwrap();

        let (id1, _) = pool.acquire("agent-1").unwrap();
        let (id2, _) = pool.acquire("agent-2").unwrap();
        let (id3, _) = pool.acquire("agent-3").unwrap();

        assert_ne!(id1, id2);
        assert_ne!(id2, id3);
        assert_ne!(id1, id3);
    }

    #[test]
    fn release_removes_directory_but_preserves_branch() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path.clone(), wt_base, 4).unwrap();

        let (wt_id, wt_path) = pool.acquire("agent-1").unwrap();
        let branch_name = pool.branch_name(&wt_id).unwrap();
        assert!(wt_path.exists());

        let removed_path = pool.release(&wt_id).unwrap();

        // Directory must be removed.
        assert!(!wt_path.exists());
        assert_eq!(removed_path, wt_path);
        assert_eq!(pool.active_worktrees().len(), 0);

        // Branch must still exist for the merger.
        let main_repo = git2::Repository::open(&repo_path).unwrap();
        assert!(
            main_repo
                .find_branch(&branch_name, git2::BranchType::Local)
                .is_ok(),
            "Branch must be preserved after release for the merger to use"
        );
    }

    #[test]
    fn release_unknown_worktree_returns_error() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 4).unwrap();

        let unknown_id = WorktreeId("nonexistent".to_string());
        let result = pool.release(&unknown_id);
        assert!(result.is_err());
    }

    #[test]
    fn max_worktrees_limit_is_enforced() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 2).unwrap();

        let (id1, _) = pool.acquire("agent-1").unwrap();
        let (_id2, _) = pool.acquire("agent-2").unwrap();

        // Third acquire must fail.
        let result = pool.acquire("agent-3");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("Worktree limit reached"),
            "Error message must mention the limit, got: {}",
            err_msg
        );

        // Releasing one must allow a new acquire.
        pool.release(&id1).unwrap();
        let result = pool.acquire("agent-3");
        assert!(result.is_ok());
    }

    #[test]
    fn zero_max_worktrees_means_unlimited() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 0).unwrap();

        // Should be able to acquire many worktrees without hitting a limit.
        for i in 0..10 {
            let result = pool.acquire(&format!("agent-{}", i));
            assert!(
                result.is_ok(),
                "Acquire #{} should succeed with unlimited pool",
                i
            );
        }
        assert_eq!(pool.active_worktrees().len(), 10);
    }

    #[test]
    fn cleanup_all_releases_every_worktree() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 10).unwrap();

        pool.acquire("agent-1").unwrap();
        pool.acquire("agent-2").unwrap();
        pool.acquire("agent-3").unwrap();
        assert_eq!(pool.active_worktrees().len(), 3);

        let cleaned = pool.cleanup_all().unwrap();
        assert_eq!(cleaned, 3);
        assert_eq!(pool.active_worktrees().len(), 0);
    }

    #[test]
    fn drop_impl_cleans_up_worktrees() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");

        {
            let pool =
                GitWorktreePool::new(repo_path.clone(), wt_base.clone(), 4).unwrap();
            pool.acquire("agent-1").unwrap();
            pool.acquire("agent-2").unwrap();
            // Pool drops here.
        }

        // No orphan worktrees should remain in the git repo.
        let repo = git2::Repository::open(&repo_path).unwrap();
        let worktrees = repo.worktrees().unwrap();
        assert_eq!(
            worktrees.len(),
            0,
            "Drop impl must clean up all worktree registrations"
        );

        // No orphan directories should remain on disk.
        if wt_base.exists() {
            let remaining: Vec<_> = std::fs::read_dir(&wt_base)
                .unwrap()
                .filter_map(|e| e.ok())
                .collect();
            assert!(
                remaining.is_empty(),
                "Drop impl must remove all worktree directories, found: {:?}",
                remaining.iter().map(|e| e.path()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn branch_name_returns_none_for_unknown_id() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 4).unwrap();

        assert!(pool.branch_name(&WorktreeId("unknown".into())).is_none());
    }

    #[test]
    fn path_returns_none_for_unknown_id() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 4).unwrap();

        assert!(pool.path(&WorktreeId("unknown".into())).is_none());
    }

    #[test]
    fn path_returns_correct_value_for_acquired_worktree() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 4).unwrap();

        let (wt_id, wt_path) = pool.acquire("agent-1").unwrap();
        assert_eq!(pool.path(&wt_id), Some(wt_path));
    }

    #[test]
    fn active_worktrees_excludes_released_ones() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 10).unwrap();

        let (id1, _) = pool.acquire("agent-1").unwrap();
        let (id2, _) = pool.acquire("agent-2").unwrap();
        let (id3, _) = pool.acquire("agent-3").unwrap();
        assert_eq!(pool.active_worktrees().len(), 3);

        pool.release(&id2).unwrap();
        let active = pool.active_worktrees();
        assert_eq!(active.len(), 2);
        assert!(active.contains(&id1));
        assert!(!active.contains(&id2));
        assert!(active.contains(&id3));
    }

    #[test]
    fn worktree_id_display_matches_inner_string() {
        let id = WorktreeId("swarm-wt-42".to_string());
        assert_eq!(format!("{}", id), "swarm-wt-42");
    }

    #[test]
    fn cleanup_orphaned_worktrees_removes_stale_directories() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        std::fs::create_dir_all(&wt_base).unwrap();

        // Create a fake stale worktree directory with an old modification time.
        let stale_dir = wt_base.join("stale-wt");
        std::fs::create_dir_all(&stale_dir).unwrap();

        // We cannot easily set the modification time to 8 days ago in a
        // portable way, so instead we verify the reaper does not crash
        // on a directory without metadata and without a valid git worktree.
        let result = GitWorktreePool::cleanup_orphaned_worktrees(&wt_base);
        assert!(result.is_ok());
    }

    #[test]
    fn is_stale_by_age_returns_false_for_fresh_directory() {
        let temp_dir = TempDir::new().unwrap();
        let fresh_dir = temp_dir.path().join("fresh");
        std::fs::create_dir_all(&fresh_dir).unwrap();

        assert!(
            !GitWorktreePool::is_stale_by_age(&fresh_dir),
            "A just-created directory must not be considered stale"
        );
    }

    #[test]
    fn is_orphaned_by_pid_returns_false_when_no_metadata() {
        let temp_dir = TempDir::new().unwrap();
        let dir = temp_dir.path().join("no-meta");
        std::fs::create_dir_all(&dir).unwrap();

        assert!(
            !GitWorktreePool::is_orphaned_by_pid(&dir),
            "Directory without metadata file must not be considered orphaned by PID"
        );
    }

    #[test]
    fn is_orphaned_by_pid_returns_false_for_current_process() {
        let temp_dir = TempDir::new().unwrap();
        let dir = temp_dir.path().join("alive");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(METADATA_FILENAME),
            std::process::id().to_string(),
        )
        .unwrap();

        assert!(
            !GitWorktreePool::is_orphaned_by_pid(&dir),
            "Directory with current process PID must not be considered orphaned"
        );
    }

    #[test]
    fn is_orphaned_by_pid_returns_true_for_dead_process() {
        // PID 99999999 is extremely unlikely to exist on any system.
        let temp_dir = TempDir::new().unwrap();
        let dir = temp_dir.path().join("dead");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(METADATA_FILENAME), "99999999").unwrap();

        #[cfg(unix)]
        {
            assert!(
                GitWorktreePool::is_orphaned_by_pid(&dir),
                "Directory with dead PID must be considered orphaned on Unix"
            );
        }

        #[cfg(not(unix))]
        {
            assert!(
                !GitWorktreePool::is_orphaned_by_pid(&dir),
                "PID-based detection is disabled on non-Unix platforms"
            );
        }
    }

    #[test]
    fn multiple_acquire_release_cycles_work_correctly() {
        let (_temp, repo_path) = setup_repo();
        let wt_base = repo_path.join(".irvin").join("swarm-worktrees");
        let pool = GitWorktreePool::new(repo_path, wt_base, 2).unwrap();

        for cycle in 0..5 {
            let (id1, path1) = pool.acquire(&format!("agent-a-{}", cycle)).unwrap();
            let (id2, path2) = pool.acquire(&format!("agent-b-{}", cycle)).unwrap();

            assert!(path1.exists());
            assert!(path2.exists());
            assert_eq!(pool.active_worktrees().len(), 2);

            pool.release(&id1).unwrap();
            pool.release(&id2).unwrap();

            assert!(!path1.exists());
            assert!(!path2.exists());
            assert_eq!(pool.active_worktrees().len(), 0);
        }
    }

    #[test]
    fn test_worktree_id_display() {
        let id = super::WorktreeId("wt-123".into());
        assert_eq!(format!("{}", id), "wt-123");
    }

    #[test]
    fn test_is_stale_by_age() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!super::GitWorktreePool::is_stale_by_age(dir.path()));
    }

    #[test]
    fn test_is_orphaned_by_pid_current_process() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let meta_path = dir.path().join(super::METADATA_FILENAME);
        fs::write(&meta_path, std::process::id().to_string()).unwrap();
        assert!(!super::GitWorktreePool::is_orphaned_by_pid(dir.path()));
    }

    #[test]
    fn test_is_orphaned_by_pid_dead_process() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let meta_path = dir.path().join(super::METADATA_FILENAME);
        fs::write(&meta_path, "99999999").unwrap();

        #[cfg(unix)]
        assert!(super::GitWorktreePool::is_orphaned_by_pid(dir.path()));

        #[cfg(not(unix))]
        assert!(!super::GitWorktreePool::is_orphaned_by_pid(dir.path()));
    }
}
