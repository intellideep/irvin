//! Git repository tools for Python FFI.
//!
//! Exposes version control operations to Python clients, enabling status
//! inspection, commit creation, branch management, diff generation, and
//! remote synchronization through the git2 library.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;

use crate::ffi::python::exceptions::IrvinBaseError;

/// Provides access to Git repository operations.
///
/// All operations execute on a dedicated blocking thread pool to avoid
/// starving the async runtime, since git2 performs synchronous I/O.
/// The workspace path is resolved from the underlying IrvinEngine.
#[gen_stub_pyclass]
#[pyclass]
pub struct GitTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for GitTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GitTools")
            .field("workspace", &self.engine.workspace_path())
            .finish()
    }
}

impl GitTools {
    /// Builds a git tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl GitTools {
    /// Retrieve the current repository status.
    ///
    /// Returns a dictionary describing the working tree state including the
    /// current branch name, whether the tree is clean, and categorized lists
    /// of modified, untracked, and staged file paths.
    ///
    /// Returns:
    ///     A dictionary with keys "branch", "is_clean", "modified",
    ///     "untracked", and "staged".
    ///
    /// Raises:
    ///     IrvinBaseError: If the workspace is not a valid git repository.
    fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ws = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                tokio::task::spawn_blocking(move || {
                    let repo = irvin_git::GitRepo::open(&ws)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    let branch = repo
                        .current_branch()
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    let statuses = repo
                        .status()
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    Ok::<_, PyErr>((branch, statuses))
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task join error: {}", e))
                })?
            }));

            match result {
                Ok(fut) => {
                    let (branch, statuses) = fut.await?;
                    Python::with_gil(|py| {
                        let modified = PyList::empty(py);
                        let untracked = PyList::empty(py);
                        let staged = PyList::empty(py);

                        for s in &statuses {
                            if s.is_modified {
                                modified.append(&s.path)?;
                            }
                            if s.is_untracked {
                                untracked.append(&s.path)?;
                            }
                            if s.is_staged {
                                staged.append(&s.path)?;
                            }
                        }

                        let dict = PyDict::new(py);
                        dict.set_item("branch", &branch)?;
                        dict.set_item("is_clean", statuses.is_empty())?;
                        dict.set_item("modified", modified)?;
                        dict.set_item("untracked", untracked)?;
                        dict.set_item("staged", staged)?;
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

    /// Stage all changes and create a new commit.
    ///
    /// Adds every modified, new, and deleted file to the index, then creates
    /// a commit on the current branch with the provided message.
    ///
    /// Args:
    ///     message: The commit message.
    ///
    /// Returns:
    ///     The full SHA-1 hash of the created commit.
    ///
    /// Raises:
    ///     IrvinBaseError: If the workspace is not a git repository, the
    ///     working tree is clean, or the commit cannot be created.
    fn commit<'py>(
        &self,
        py: Python<'py>,
        message: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ws = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                tokio::task::spawn_blocking(move || {
                    let repo = irvin_git::GitRepo::open(&ws)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    let oid = repo
                        .commit_all(&message)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    Ok::<_, PyErr>(oid.to_string())
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task join error: {}", e))
                })?
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// List all local branches in the repository.
    ///
    /// Returns:
    ///     A list of branch name strings.
    ///
    /// Raises:
    ///     IrvinBaseError: If the workspace is not a valid git repository.
    fn branches<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ws = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                tokio::task::spawn_blocking(move || {
                    let repo = irvin_git::GitRepo::open(&ws)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    repo.list_branches()
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task join error: {}", e))
                })?
            }));

            match result {
                Ok(fut) => {
                    let branch_names = fut.await?;
                    Python::with_gil(|py| {
                        let list = PyList::new(py, &branch_names)?;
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

    /// Generate a unified diff of working tree or staged changes.
    ///
    /// When no file path is specified, returns the diff for the entire
    /// repository. The staged parameter controls whether to diff the index
    /// against HEAD or the working tree against the index.
    ///
    /// Args:
    ///     file_path: Optional path to restrict the diff to a single file.
    ///     staged: If true, diff the index against HEAD. If false, diff the
    ///         working tree against the index. Defaults to false.
    ///
    /// Returns:
    ///     A unified diff string in standard patch format.
    ///
    /// Raises:
    ///     IrvinBaseError: If the workspace is not a valid git repository.
    #[pyo3(signature = (file_path=None, staged=false))]
    fn diff<'py>(
        &self,
        py: Python<'py>,
        file_path: Option<String>,
        staged: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ws = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                tokio::task::spawn_blocking(move || {
                    let repo = irvin_git::GitRepo::open(&ws)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    repo.diff(file_path.as_deref(), staged)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task join error: {}", e))
                })?
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Undo the last commit with a soft reset.
    ///
    /// Moves HEAD to the parent commit while preserving all changes in the
    /// staging area. No working tree files are modified.
    ///
    /// Returns:
    ///     A dictionary with keys "success", "action", "branch",
    ///     "has_commits", and "warning".
    ///
    /// Raises:
    ///     IrvinBaseError: If the repository has no parent commit to reset to.
    fn undo_soft<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ws = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                tokio::task::spawn_blocking(move || {
                    let repo = irvin_git::GitRepo::open(&ws)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    repo.undo_soft()
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    let branch = repo
                        .current_branch()
                        .unwrap_or_else(|_| "unknown".to_string());
                    let has_commits = repo.has_commits();

                    Ok::<_, PyErr>((branch, has_commits))
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task join error: {}", e))
                })?
            }));

            match result {
                Ok(fut) => {
                    let (branch, has_commits) = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("success", true)?;
                        dict.set_item("action", "undo_soft")?;
                        dict.set_item("branch", &branch)?;
                        dict.set_item("has_commits", has_commits)?;
                        dict.set_item("warning", py.None())?;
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

    /// Undo the last commit with a hard reset.
    ///
    /// Moves HEAD to the parent commit and discards all uncommitted changes
    /// in both the staging area and the working tree. This operation is
    /// destructive and cannot be reversed.
    ///
    /// Returns:
    ///     A dictionary with keys "success", "action", "branch",
    ///     "has_commits", and "warning".
    ///
    /// Raises:
    ///     IrvinBaseError: If the repository has no parent commit to reset to.
    fn undo_hard<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ws = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                tokio::task::spawn_blocking(move || {
                    let repo = irvin_git::GitRepo::open(&ws)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    repo.undo_hard()
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    let branch = repo
                        .current_branch()
                        .unwrap_or_else(|_| "unknown".to_string());
                    let has_commits = repo.has_commits();

                    Ok::<_, PyErr>((branch, has_commits))
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task join error: {}", e))
                })?
            }));

            match result {
                Ok(fut) => {
                    let (branch, has_commits) = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("success", true)?;
                        dict.set_item("action", "undo_hard")?;
                        dict.set_item("branch", &branch)?;
                        dict.set_item("has_commits", has_commits)?;
                        dict.set_item(
                            "warning",
                            "All unstaged changes have been discarded",
                        )?;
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

    /// Retrieve the commit history log.
    ///
    /// Returns commits in reverse chronological order, starting from HEAD.
    /// Each entry includes the abbreviated hash, first line of the commit
    /// message, author name, and formatted date.
    ///
    /// Args:
    ///     max_commits: Maximum number of commits to return. Defaults to 20.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing "hash", "message",
    ///     "author", and "date" keys.
    ///
    /// Raises:
    ///     IrvinBaseError: If the workspace is not a valid git repository.
    #[pyo3(signature = (max_commits=20))]
    fn log<'py>(
        &self,
        py: Python<'py>,
        max_commits: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ws = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                tokio::task::spawn_blocking(move || {
                    let repo = irvin_git::GitRepo::open(&ws)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    repo.log(max_commits)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task join error: {}", e))
                })?
            }));

            match result {
                Ok(fut) => {
                    let commits = fut.await?;
                    Python::with_gil(|py| {
                        let list = PyList::empty(py);
                        for c in &commits {
                            let dict = PyDict::new(py);
                            dict.set_item("hash", &c.hash)?;
                            dict.set_item("message", &c.message)?;
                            dict.set_item("author", &c.author)?;
                            dict.set_item("date", &c.date)?;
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

    /// Push a branch to a remote repository.
    ///
    /// Attempts SSH authentication first via ssh-agent or local keys, then
    /// falls back to token-based HTTPS authentication from the OS keychain
    /// if SSH fails with an authentication error.
    ///
    /// Args:
    ///     remote: Name of the remote. Defaults to "origin".
    ///     branch: Name of the branch to push. Defaults to "main".
    ///
    /// Returns:
    ///     True on successful push.
    ///
    /// Raises:
    ///     IrvinBaseError: If the remote is not found, authentication fails
    ///     on both methods, or the push is rejected by the server.
    #[pyo3(signature = (remote="origin", branch="main"))]
    fn push<'py>(
        &self,
        py: Python<'py>,
        remote: &str,
        branch: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ws = self.engine.workspace_path().to_path_buf();
        let remote = remote.to_string();
        let branch = branch.to_string();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                tokio::task::spawn_blocking(move || {
                    let repo = irvin_git::GitRepo::open(&ws)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    repo.push(&remote, &branch)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    Ok::<_, PyErr>(true)
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task join error: {}", e))
                })?
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Fetch updates from a remote repository.
    ///
    /// Retrieves all branch references from the specified remote without
    /// merging them into the local branches.
    ///
    /// Args:
    ///     remote: Name of the remote to fetch from.
    ///
    /// Returns:
    ///     True on successful fetch.
    ///
    /// Raises:
    ///     IrvinBaseError: If the remote is not found or authentication fails.
    fn fetch<'py>(
        &self,
        py: Python<'py>,
        remote: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ws = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                tokio::task::spawn_blocking(move || {
                    let repo = irvin_git::GitRepo::open(&ws)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    repo.fetch(&remote)
                        .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

                    Ok::<_, PyErr>(true)
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task join error: {}", e))
                })?
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    fn __repr__(&self) -> String {
        let ws = self.engine.workspace_path().display();
        format!("GitTools(workspace={})", ws)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<IrvinEngine> {
        let config =
            irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_git_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = GitTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("GitTools"));
        assert!(repr.contains("workspace="));
    }

    #[test]
    fn test_git_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = GitTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("GitTools"));
        assert!(debug_str.contains("workspace"));
    }
}
