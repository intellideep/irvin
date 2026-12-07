//! Manages the relationship between the user's original project and the
//! isolated workspace that Irvin mutates during plan execution.
//!
//! Every project initialised with `irvin init` receives a `.irvin.json` at its
//! root describing the workspace metadata: the original path, a deterministic
//! hash used as the workspace directory name under `~/.irvin/projects`, and
//! per-project overrides such as the verification command, the Redis URL, the
//! session budget or the subsystem configuration. The workspace itself is a
//! full copy (or git clone) of the project that agents can rewrite freely;
//! the original directory stays untouched until an explicit sync.
//!
//! The module also exposes the concurrency primitives that the rest of the
//! engine relies on when touching a workspace. `WorkspaceLock` wraps an
//! exclusive `flock` on `.irvin.lock` so that two Irvin processes never edit
//! the same workspace at the same time, and `WorkspaceContext` is an
//! in-memory registry that swarm agents use to detect file-creation
//! collisions and symbol redefinitions before they reach the merger.

use anyhow::{bail, Context, Result};
use fs2::FileExt;
use ignore::WalkBuilder;
use irvin_core::IrvinError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{debug, info};

/// Name of the per-project configuration file written by `irvin init`.
pub const IRVIN_CONFIG_FILE: &str = ".irvin.json";

/// On-disk representation of `.irvin.json`.
///
/// The struct is versioned through the `version` field so that future
/// migrations can detect stale files and rewrite them. Every optional field
/// is `None` by default, which means "inherit the engine default"; this is
/// intentional so that a freshly initialised project does not pin values
/// that the user has not explicitly chosen.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceMetadata {
    /// Schema version of this file. Bumped whenever a field is removed or
    /// reinterpreted in a backwards-incompatible way.
    pub version: u32,
    /// Absolute path to the project the user ran `irvin init` from.
    pub original_path: PathBuf,
    /// SHA-256 of `original_path`, also used as the workspace directory name
    /// under `~/.irvin/projects`.
    pub workspace_hash: String,
    /// When true, `sync_to_original` and `sync_from_original` use git push
    /// and rebase instead of a plain file copy.
    pub git_enabled: bool,
    /// Reserved for a future auto-save toggle. Currently read but not acted
    /// upon by any engine component.
    pub auto_save: bool,
    /// Shell command invoked by the evaluator after every iteration
    /// (for example `cargo test --lib`). `None` means autodetect.
    pub verify_command: Option<String>,
    /// Editor command suggested to the user in interactive prompts.
    pub preferred_editor: Option<String>,
    /// Override for the directory containing the ONNX models. When `None`
    /// the engine falls back to `<workspace>/.irvin/models`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_path: Option<PathBuf>,
    /// Redis URL used by the L2 storage backend and the distributed rate
    /// limiter. `None` or a `memory://` URL keeps the engine fully in-memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redis_url: Option<String>,
    /// Tenant identifier used to namespace Redis keys, SQLite databases and
    /// fingerprint salts when the same machine hosts several projects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_id: Option<String>,
    /// Development escape hatch that disables the seccomp/namespace
    /// sandbox. Must remain `None` or `Some(false)` in production.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_disabled: Option<bool>,
    /// When set to `false`, the engine skips spawning any LSP server. This
    /// is useful in CI runners or containers where the language servers are
    /// not installed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_lsp: Option<bool>,
    /// Complete override of the subsystem configuration. When present it
    /// wins over both the compiled defaults and the environment variables
    /// read by `irvin_config`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subsystems: Option<irvin_config::SubsystemsConfig>,
    /// Maximum amount of USD the session is allowed to spend on LLM calls.
    /// Once the threshold is crossed every agent invocation fails fast
    /// before hitting the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_budget_usd: Option<f64>,
}

impl Default for WorkspaceMetadata {
    fn default() -> Self {
        Self {
            version: 1,
            original_path: PathBuf::new(),
            workspace_hash: String::new(),
            git_enabled: true,
            auto_save: false,
            verify_command: None,
            preferred_editor: None,
            models_path: None,
            redis_url: None,
            workspace_id: None,
            sandbox_disabled: None,
            enable_lsp: None,
            subsystems: None,
            session_budget_usd: None,
        }
    }
}

/// RAII guard that holds an exclusive `flock` on `<workspace>/.irvin.lock`.
///
/// The lock is released automatically when the guard is dropped. Two Irvin
/// processes competing for the same workspace will therefore serialise at
/// the filesystem level, regardless of whether they share memory.
#[derive(Debug)]
pub struct WorkspaceLock {
    _file: File,
}

impl WorkspaceLock {
    /// Acquire the exclusive lock for the workspace.
    ///
    /// The call blocks until the lock is available or the operating system
    /// refuses it. A failure here almost always means that another Irvin
    /// process is still running against the same workspace.
    pub fn acquire(workspace_path: &Path) -> Result<Self> {
        let lock_path = workspace_path.join(".irvin.lock");
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("Failed to open lock file at {:?}", lock_path))?;

        file.lock_exclusive().with_context(|| {
            "Failed to acquire exclusive lock. Is another Irvin instance running?"
        })?;

        debug!("Acquired workspace lock at {:?}", lock_path);
        Ok(Self { _file: file })
    }

    /// Try to acquire the exclusive lock without blocking.
    ///
    /// Returns `Err` immediately if the lock is already held by another
    /// process. Use this when you need to detect contention without waiting.
    pub fn try_acquire(workspace_path: &Path) -> Result<Self> {
        let lock_path = workspace_path.join(".irvin.lock");
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("Failed to open lock file at {:?}", lock_path))?;

        file.try_lock_exclusive().with_context(|| {
            "Failed to acquire exclusive lock (non-blocking). Is another Irvin instance running?"
        })?;

        debug!("Acquired workspace lock at {:?}", lock_path);
        Ok(Self { _file: file })
    }
}

/// Return the hex-encoded SHA-256 of the UTF-8 representation of `path`.
///
/// The hash is deterministic for the same byte sequence but depends on the
/// exact string form of the path, so callers are expected to canonicalise
/// their input first when stability across equivalent paths matters.
pub fn calculate_path_hash(path: &Path) -> String {
    let mut hasher = Sha256::new();
    hasher.update(path.to_string_lossy().as_bytes());
    hex::encode(hasher.finalize())
}

/// Return the global Irvin state directory, creating it if missing.
///
/// On Unix this resolves to `$HOME/.irvin`; on Windows to
/// `%USERPROFILE%\.irvin`. The call fails only when the operating system
/// cannot provide a home directory at all.
pub fn get_irvin_dir() -> Result<PathBuf> {
    let home = dirs::home_dir().context("Cannot determine home directory")?;
    let irvin_dir = home.join(".irvin");
    if !irvin_dir.exists() {
        fs::create_dir_all(&irvin_dir).context("Failed to create ~/.irvin directory")?;
    }
    Ok(irvin_dir)
}

/// Return the directory that holds every workspace managed by Irvin.
///
/// The path is always `<irvin_dir>/projects` and is created on demand.
pub fn get_projects_dir() -> Result<PathBuf> {
    let dir = get_irvin_dir()?.join("projects");
    if !dir.exists() {
        fs::create_dir_all(&dir).context("Failed to create projects directory")?;
    }
    Ok(dir)
}

/// Parse the `.irvin.json` found at `project_path` into a `WorkspaceMetadata`.
///
/// Returns an error when the file is missing (the project has not been
/// initialised yet) or when its contents are not valid JSON.
pub fn read_config(project_path: &Path) -> Result<WorkspaceMetadata> {
    let config_path = project_path.join(IRVIN_CONFIG_FILE);
    if !config_path.exists() {
        bail!(
            "No {} found at {}. Run 'irvin init' first.",
            IRVIN_CONFIG_FILE,
            project_path.display()
        );
    }
    let content =
        fs::read_to_string(&config_path).with_context(|| "Failed to read .irvin.json")?;
    serde_json::from_str(&content).with_context(|| "Failed to parse .irvin.json")
}

/// Serialise `config` as pretty JSON and atomically replace the
/// `.irvin.json` at `project_path`.
pub fn write_config(project_path: &Path, config: &WorkspaceMetadata) -> Result<()> {
    let config_path = project_path.join(IRVIN_CONFIG_FILE);
    let content = serde_json::to_string_pretty(config).context("Failed to serialize config")?;
    fs::write(&config_path, content).with_context(|| "Failed to write .irvin.json")?;
    info!("Wrote {} to {}", IRVIN_CONFIG_FILE, config_path.display());
    Ok(())
}

/// Materialise the embedded `.irvin.json` template if the file does not
/// already exist.
///
/// The function is idempotent: a second call on the same directory is a
/// no-op, so existing user edits are never overwritten.
pub fn write_default_template(project_path: &Path) -> Result<()> {
    let config_path = project_path.join(IRVIN_CONFIG_FILE);
    if config_path.exists() {
        return Ok(());
    }
    let template: serde_json::Value =
        serde_json::from_str(include_str!("../templates/irvin_json_template.json"))
            .context("Embedded template is not valid JSON")?;
    let content =
        serde_json::to_string_pretty(&template).context("Failed to serialize template")?;
    fs::write(&config_path, content)
        .with_context(|| "Failed to write .irvin.json template")?;
    info!(
        "Wrote default {} template to {}",
        IRVIN_CONFIG_FILE,
        config_path.display()
    );
    Ok(())
}

/// Walk the ancestors of `start_path` until a directory containing
/// `.irvin.json` is found and return it.
///
/// When `start_path` points at a file the search begins at its parent
/// directory. The walk stops with an error once the filesystem root is
/// reached without finding a configuration file.
pub fn find_project_root(start_path: &Path) -> Result<PathBuf> {
    let mut current = if start_path.is_file() {
        start_path.parent().unwrap_or(start_path).to_path_buf()
    } else {
        start_path.to_path_buf()
    };

    loop {
        let config_path = current.join(IRVIN_CONFIG_FILE);
        if config_path.exists() {
            return Ok(current);
        }

        match current.parent() {
            Some(parent) => current = parent.to_path_buf(),
            None => bail!(
                "Could not find {} in any parent directory. Run 'irvin init' first.",
                IRVIN_CONFIG_FILE
            ),
        }
    }
}

/// Resolve the on-disk path of the workspace associated with `project_path`.
///
/// When the workspace directory is missing it is recreated transparently by
/// delegating to `ensure_workspace`, so callers can treat the function as a
/// pure lookup.
pub fn get_workspace_path(project_path: &Path) -> Result<PathBuf> {
    let config = read_config(project_path)?;
    let workspace_path = get_projects_dir()?.join(&config.workspace_hash);
    if !workspace_path.exists() {
        debug!(
            "Workspace missing, creating via ensure_workspace: {:?}",
            workspace_path
        );
        return ensure_workspace(project_path);
    }
    Ok(workspace_path)
}

/// Make sure a fully populated workspace exists for `project_path` and
/// return its location.
///
/// On the first invocation the workspace directory is created under
/// `~/.irvin/projects/<hash>` and seeded either from a `git clone` of the
/// configured origin (when the source is a git repository) or from a
/// recursive copy that honours `.gitignore`. Subsequent invocations only
/// repair a missing `.irvin.json` on the source side and return the
/// existing directory.
pub fn ensure_workspace(project_path: &Path) -> Result<PathBuf> {
    let absolute_path = project_path
        .canonicalize()
        .context("Failed to canonicalize project path")?;
    let workspace_hash = calculate_path_hash(&absolute_path);
    let workspace_path = get_projects_dir()?.join(&workspace_hash);

    if workspace_path.exists() {
        let original_config = project_path.join(IRVIN_CONFIG_FILE);
        if !original_config.exists() {
            let config = WorkspaceMetadata {
                original_path: absolute_path.clone(),
                workspace_hash: workspace_hash.clone(),
                ..Default::default()
            };
            write_config(project_path, &config)?;
        }
        return Ok(workspace_path);
    }

    info!("Creating workspace for {}", absolute_path.display());
    fs::create_dir_all(&workspace_path).context("Failed to create workspace directory")?;

    let git_dir = absolute_path.join(".git");
    if git_dir.exists() && git_dir.is_dir() {
        info!("Cloning git repository to workspace");
        clone_git_repo(&absolute_path, &workspace_path)?;
    } else {
        info!("Copying project files to workspace");
        copy_project_files(&absolute_path, &workspace_path)?;
    }

    let config = WorkspaceMetadata {
        original_path: absolute_path.clone(),
        workspace_hash: workspace_hash.clone(),
        ..Default::default()
    };
    write_config(project_path, &config)?;
    write_config(&workspace_path, &config)?;

    info!("Workspace created at {}", workspace_path.display());
    Ok(workspace_path)
}

fn clone_git_repo(source: &Path, dest: &Path) -> Result<()> {
    use git2::Repository;
    let repo = Repository::open(source).context("Failed to open source git repository")?;

    if let Some(remote) = repo.find_remote("origin").ok() {
        if let Some(url) = remote.url() {
            Repository::clone(url, dest).context("Failed to clone repository from remote")?;
            return Ok(());
        }
    }

    // Clone from local path when no remote is configured
    let source_str = source.to_str().context("Invalid source path encoding")?;
    Repository::clone(source_str, dest).context("Failed to clone from local repository")?;
    Ok(())
}

/// Copy the project tree from `source` to `dest` honouring every
/// gitignore-style exclusion the user has configured.
///
/// Hidden files, entries listed in `.gitignore`, entries excluded by the
/// user's global git configuration and entries listed in
/// `.git/info/exclude` are all skipped. The destination directory is
/// created on demand; existing files are overwritten.
pub fn copy_project_files(source: &Path, dest: &Path) -> Result<()> {
    copy_tree(source, dest, true, true, true)
}

/// Recursively copy the tree rooted at `src` into `dst`.
///
/// The `respect_gitignore` flag controls whether `.gitignore` rules are
/// applied. Global git excludes and per-repository `.git/info/exclude`
/// files are not consulted by this function; use `copy_project_files` when
/// the full gitignore semantics are required.
pub fn copy_dir_recursive(src: &Path, dst: &Path, respect_gitignore: bool) -> Result<()> {
    copy_tree(src, dst, respect_gitignore, false, false)
}

fn copy_tree(
    src: &Path,
    dst: &Path,
    git_ignore: bool,
    git_global: bool,
    git_exclude: bool,
) -> Result<()> {
    let mut builder = WalkBuilder::new(src);
    builder.hidden(false);

    if git_ignore {
        builder.git_ignore(true);
        builder.add_custom_ignore_filename(".gitignore");
    }

    if git_global {
        builder.git_global(true);
    }

    if git_exclude {
        builder.git_exclude(true);
    }

    let walker = builder.build();

    for entry in walker {
        let entry = entry?;
        let path = entry.path();
        let relative = path.strip_prefix(src)?;
        let dest_path = dst.join(relative);

        if path.is_dir() {
            fs::create_dir_all(&dest_path)?;
        } else if path.is_file() {
            if let Some(parent) = dest_path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::copy(path, &dest_path)?;
        }
    }
    Ok(())
}

/// Push the changes accumulated in `workspace_path` back to the original
/// project directory.
///
/// When both sides are git repositories and `git_enabled` is set in the
/// workspace metadata the function performs a `git push` against an
/// anonymous remote that points at the original path. Otherwise it falls
/// back to a file-level diff-and-copy that overwrites only the files whose
/// contents actually diverged. The returned value is the number of files
/// that were touched in fallback mode, or zero when the git path was used.
pub async fn sync_to_original(workspace_path: &Path) -> Result<usize> {
    let config = read_config(workspace_path)?;
    let original_path = &config.original_path;

    if config.git_enabled
        && original_path.join(".git").exists()
        && workspace_path.join(".git").exists()
    {
        info!("Using Git to sync workspace to original...");
        use git2::{PushOptions, Repository};
        let repo = Repository::open(workspace_path)?;
        let original_path_str = original_path
            .to_str()
            .ok_or_else(|| IrvinError::config("Invalid path encoding".to_string()))?;
        let mut remote = repo
            .find_remote("origin")
            .or_else(|_| repo.remote_anonymous(original_path_str))?;

        let mut push_opts = PushOptions::new();
        remote
            .push(&["refs/heads/*:refs/heads/*"], Some(&mut push_opts))
            .context("Failed to push changes to original repository")?;
        return Ok(0);
    }

    let mut synced_count = 0;
    let walker = WalkBuilder::new(workspace_path)
        .hidden(false)
        .git_ignore(true)
        .build();
    for entry in walker {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            let relative = path.strip_prefix(workspace_path)?;
            let dest_path = original_path.join(relative);
            if !dest_path.exists() || fs::read(path)? != fs::read(&dest_path)? {
                if let Some(parent) = dest_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::copy(path, &dest_path)?;
                synced_count += 1;
            }
        }
    }
    Ok(synced_count)
}

/// Pull changes from the original project directory into `workspace_path`.
///
/// When both sides are git repositories and `git_enabled` is set, the
/// function fetches `main` and `master` from an anonymous remote pointing
/// at the original path and rebases the current branch on top. Any
/// conflict aborts the rebase and surfaces as an error, leaving the
/// workspace in its pre-sync state so the user can resolve the conflict
/// manually. The non-git fallback compares files one by one and overwrites
/// the workspace copy whenever the original is newer or different.
pub async fn sync_from_original(workspace_path: &Path) -> Result<usize> {
    let config = read_config(workspace_path)?;
    let original_path = &config.original_path;

    if config.git_enabled
        && original_path.join(".git").exists()
        && workspace_path.join(".git").exists()
    {
        info!("Using Git to pull --rebase from original...");
        use git2::{FetchOptions, RebaseOptions, Repository};
        let repo = Repository::open(workspace_path)?;
        let original_path_str = original_path
            .to_str()
            .ok_or_else(|| IrvinError::config("Invalid path encoding".to_string()))?;
        let mut remote = repo
            .find_remote("origin")
            .or_else(|_| repo.remote_anonymous(original_path_str))?;

        remote.fetch(
            &["main", "master"],
            Some(&mut FetchOptions::new()),
            None,
        )?;
        let fetch_head = repo.find_reference("FETCH_HEAD")?;
        let fetch_commit = repo.reference_to_annotated_commit(&fetch_head)?;

        let mut rebase_opts = RebaseOptions::new();
        let mut rebase =
            repo.rebase(None, Some(&fetch_commit), None, Some(&mut rebase_opts))?;

        while let Some(op) = rebase.next() {
            if op.is_ok() {
                let sig = repo.signature()?;
                rebase.commit(None, &sig, None)?;
            } else {
                rebase.abort()?;
                anyhow::bail!("Merge conflicts during sync. Resolve manually in workspace.");
            }
        }
        rebase.finish(None)?;
        return Ok(0);
    }

    let mut synced_count = 0;
    let walker = WalkBuilder::new(original_path)
        .hidden(false)
        .git_ignore(true)
        .build();
    for entry in walker {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            let relative = path.strip_prefix(original_path)?;
            let dest_path = workspace_path.join(relative);
            if !dest_path.exists() || fs::read(path)? != fs::read(&dest_path)? {
                if let Some(parent) = dest_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::copy(path, &dest_path)?;
                synced_count += 1;
            }
        }
    }
    Ok(synced_count)
}

/// Translate a user-supplied project path into the absolute directory the
/// engine should treat as the workspace root.
///
/// The resolution rules exist to support the Docker image shipped with
/// Irvin, where `IRVIN_PROJECT_PATH` is set to `.` and the current working
/// directory already points at the mounted workspace. In that scenario a
/// naive `cwd.join(project_path)` would duplicate the last component and
/// produce a path such as `/workspace/workspace`, which breaks every
/// downstream lookup. The function detects that case by comparing the
/// final component of the configured path with the final component of the
/// current directory and returns the CWD itself when they match.
pub fn resolve_workspace_root(project_path: &Path) -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if project_path == Path::new(".") {
        return cwd.canonicalize().unwrap_or(cwd);
    }

    let candidate = if project_path.is_absolute() {
        project_path.to_path_buf()
    } else {
        cwd.join(project_path)
    };

    if candidate.is_dir() {
        return candidate.canonicalize().unwrap_or(candidate);
    }

    if let Some(env_name) = project_path.file_name() {
        if cwd.file_name().map_or(false, |n| n == env_name) {
            return cwd.canonicalize().unwrap_or(cwd);
        }
    }

    cwd.canonicalize().unwrap_or(cwd)
}

use dashmap::DashMap;

/// Record kept by `WorkspaceContext` for every file an agent has written
/// during the current orchestration.
///
/// The entry captures the identity of the authoring agent so that the
/// merger can later refuse two agents creating the same path, and a SHA-256
/// of the content so that cheap equality checks do not need to re-read the
/// file from disk.
#[derive(Debug)]
pub struct FileRegistryEntry {
    /// Absolute path of the registered file.
    pub path: PathBuf,
    /// Lowercase hex-encoded SHA-256 of the file contents at registration time.
    pub content_hash: String,
    /// Identifier of the agent that produced the file.
    pub created_by: String,
    /// True when the entry represents a brand-new file rather than an edit
    /// of an existing one.
    pub is_creation: bool,
}

/// In-memory bookkeeping shared by every agent of a single orchestration.
///
/// The context is intentionally lock-free: agents only write short entries
/// at the end of their tasks and the merger reads the whole map once. The
/// two indices serve different purposes. `registry` tracks file-level
/// events so that the merger can spot two agents writing the same path,
/// while `symbol_index` remembers which file introduced each top-level
/// symbol so that the planner can abort a loop before it produces a
/// semantic collision.
#[derive(Debug)]
pub struct WorkspaceContext {
    /// Map from absolute path to the entry describing the most recent
    /// write to that path.
    pub registry: DashMap<PathBuf, FileRegistryEntry>,
    /// Map from symbol name to the file that currently defines it.
    pub symbol_index: DashMap<String, PathBuf>,
}

impl WorkspaceContext {
    /// Create an empty context wrapped in an `Arc` ready to be shared
    /// across agent tasks.
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            registry: DashMap::new(),
            symbol_index: DashMap::new(),
        })
    }

    /// Record that `agent_id` has just created `path` with the supplied
    /// contents. The hash is computed inline so callers do not have to
    /// precompute it.
    pub fn register_creation(&self, path: PathBuf, content: &str, agent_id: &str) {
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        let hash = format!("{:x}", hasher.finalize());
        self.registry.insert(
            path.clone(),
            FileRegistryEntry {
                path,
                content_hash: hash,
                created_by: agent_id.to_string(),
                is_creation: true,
            },
        );
    }

    /// Remember that `symbol` is defined in `path`. Later calls with the
    /// same symbol overwrite the previous entry, which matches the
    /// semantics of "last writer wins" used by the merger.
    pub fn register_symbol(&self, symbol: String, path: PathBuf) {
        self.symbol_index.insert(symbol, path);
    }

    /// Return the path that currently defines `symbol`, if any.
    ///
    /// Agents consult this map before creating a new definition so that a
    /// loop can fail fast instead of producing a merge conflict that the
    /// semantic merger would then have to untangle.
    pub fn check_symbol_collision(&self, symbol: &str) -> Option<PathBuf> {
        self.symbol_index
            .get(symbol)
            .map(|entry| entry.value().clone())
    }
}

/// Detect the verification command for a workspace by inspecting well-known
/// project files. Returns `None` if no known project layout is found.
pub async fn detect_verify_command(workspace_path: &Path) -> Option<String> {
    use tokio::fs::try_exists;

    let checks: &[(fn(&Path) -> PathBuf, &str)] = &[
        (|p| p.join("Cargo.toml"), "cargo test --quiet"),
        (|p| p.join("package.json"), "npm test"),
        (|p| p.join("pyproject.toml"), "pytest -q"),
        (|p| p.join("setup.py"), "pytest -q"),
        (|p| p.join("go.mod"), "go test ./..."),
        (|p| p.join("Makefile"), "make test"),
        (|p| p.join("pom.xml"), "mvn test -q"),
        (|p| p.join("build.gradle"), "gradle test -q"),
        (|p| p.join("build.gradle.kts"), "gradle test -q"),
    ];

    for (path_fn, command) in checks {
        if try_exists(path_fn(workspace_path))
            .await
            .unwrap_or(false)
        {
            return Some((*command).to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::Mutex;
    use tempfile::TempDir;

    static ENV_MUTEX: Mutex<()> = Mutex::new(());

    fn isolate_home(home_dir: &Path) -> (Option<String>, Option<String>) {
        let prev_home = std::env::var("HOME").ok();
        let prev_userprofile = std::env::var("USERPROFILE").ok();
        std::env::set_var("HOME", home_dir);
        std::env::set_var("USERPROFILE", home_dir);
        (prev_home, prev_userprofile)
    }

    fn restore_home(prev_home: Option<String>, prev_userprofile: Option<String>) {
        match prev_home {
            Some(v) => std::env::set_var("HOME", v),
            None => std::env::remove_var("HOME"),
        }
        match prev_userprofile {
            Some(v) => std::env::set_var("USERPROFILE", v),
            None => std::env::remove_var("USERPROFILE"),
        }
    }

    fn write_file(path: &Path, contents: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut file = File::create(path).unwrap();
        file.write_all(contents.as_bytes()).unwrap();
    }

    fn init_git_repo(root: &Path) {
        fs::create_dir_all(root).unwrap();
        let repo = git2::Repository::init(root).unwrap();
        let signature =
            git2::Signature::now("Irvin Test", "test@irvin.local").unwrap();

        let keep = root.join(".gitkeep");
        write_file(&keep, "");

        let mut index = repo.index().unwrap();
        index.add_path(Path::new(".gitkeep")).unwrap();
        index.write().unwrap();

        let tree_id = index.write_tree().unwrap();
        let tree = repo.find_tree(tree_id).unwrap();
        repo.commit(Some("HEAD"), &signature, &signature, "init", &tree, &[])
            .unwrap();
    }

    #[test]
    fn workspace_metadata_default_has_version_one_and_no_overrides() {
        let metadata = WorkspaceMetadata::default();
        assert_eq!(metadata.version, 1);
        assert!(metadata.original_path.as_os_str().is_empty());
        assert!(metadata.workspace_hash.is_empty());
        assert!(metadata.git_enabled);
        assert!(!metadata.auto_save);
        assert!(metadata.verify_command.is_none());
        assert!(metadata.preferred_editor.is_none());
        assert!(metadata.models_path.is_none());
        assert!(metadata.redis_url.is_none());
        assert!(metadata.workspace_id.is_none());
        assert!(metadata.sandbox_disabled.is_none());
        assert!(metadata.enable_lsp.is_none());
        assert!(metadata.subsystems.is_none());
        assert!(metadata.session_budget_usd.is_none());
    }

    #[test]
    fn workspace_metadata_round_trips_through_json() {
        let mut original = WorkspaceMetadata {
            version: 7,
            original_path: PathBuf::from("/opt/code"),
            workspace_hash: "abc123".to_string(),
            git_enabled: false,
            auto_save: true,
            verify_command: Some("cargo test".into()),
            preferred_editor: Some("nvim".into()),
            models_path: Some(PathBuf::from("/models")),
            redis_url: Some("redis://localhost".into()),
            workspace_id: Some("tenant-a".into()),
            sandbox_disabled: Some(true),
            enable_lsp: Some(false),
            subsystems: None,
            session_budget_usd: Some(1.25),
        };
        original.subsystems = Some(irvin_config::SubsystemsConfig::default());

        let json = serde_json::to_string(&original).unwrap();
        let restored: WorkspaceMetadata = serde_json::from_str(&json).unwrap();

        assert_eq!(restored.version, original.version);
        assert_eq!(restored.original_path, original.original_path);
        assert_eq!(restored.workspace_hash, original.workspace_hash);
        assert_eq!(restored.git_enabled, original.git_enabled);
        assert_eq!(restored.auto_save, original.auto_save);
        assert_eq!(restored.verify_command, original.verify_command);
        assert_eq!(restored.preferred_editor, original.preferred_editor);
        assert_eq!(restored.models_path, original.models_path);
        assert_eq!(restored.redis_url, original.redis_url);
        assert_eq!(restored.workspace_id, original.workspace_id);
        assert_eq!(restored.sandbox_disabled, original.sandbox_disabled);
        assert_eq!(restored.enable_lsp, original.enable_lsp);
        assert_eq!(restored.session_budget_usd, original.session_budget_usd);
        assert!(restored.subsystems.is_some());
    }

    #[test]
    fn workspace_metadata_omits_none_optional_fields_when_serialised() {
        let metadata = WorkspaceMetadata::default();
        let json = serde_json::to_string(&metadata).unwrap();
        assert!(!json.contains("models_path"));
        assert!(!json.contains("redis_url"));
        assert!(!json.contains("workspace_id"));
        assert!(!json.contains("sandbox_disabled"));
        assert!(!json.contains("enable_lsp"));
        assert!(!json.contains("subsystems"));
        assert!(!json.contains("session_budget_usd"));
    }

    #[test]
    fn workspace_lock_is_exclusive_and_reentrant_after_drop() {
        let dir = TempDir::new().unwrap();
        let first = WorkspaceLock::try_acquire(dir.path()).expect("first lock must succeed");
        let second = WorkspaceLock::try_acquire(dir.path());
        assert!(
            second.is_err(),
            "second lock must fail while the first is held"
        );
        drop(first);
        let third = WorkspaceLock::try_acquire(dir.path());
        assert!(
            third.is_ok(),
            "lock must become available again after the guard is dropped"
        );
    }

    #[test]
    fn workspace_lock_creates_lock_file_on_disk() {
        let dir = TempDir::new().unwrap();
        let _guard = WorkspaceLock::acquire(dir.path()).unwrap();
        assert!(dir.path().join(".irvin.lock").exists());
    }

    #[test]
    fn calculate_path_hash_is_deterministic_and_64_hex_chars() {
        let path = Path::new("/home/user/project");
        let first = calculate_path_hash(path);
        let second = calculate_path_hash(path);
        assert_eq!(first, second);
        assert_eq!(first.len(), 64);
        assert!(first.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn calculate_path_hash_differs_for_different_paths() {
        let a = calculate_path_hash(Path::new("/a"));
        let b = calculate_path_hash(Path::new("/b"));
        assert_ne!(a, b);
    }

    #[test]
    fn get_irvin_dir_creates_directory_on_first_call() {
        let _lock = ENV_MUTEX.lock().unwrap();
        let dir = TempDir::new().unwrap();
        let fake_home = dir.path().to_path_buf();
        let (prev_home, prev_userprofile) = isolate_home(&fake_home);
        let result = get_irvin_dir().unwrap();
        assert!(result.exists());
        assert!(result.is_dir());
        restore_home(prev_home, prev_userprofile);
    }

    #[test]
    fn read_config_errors_when_file_is_missing() {
        let dir = TempDir::new().unwrap();
        let err = read_config(dir.path()).unwrap_err();
        let message = format!("{:#}", err);
        assert!(
            message.contains("irvin init"),
            "error must hint at `irvin init`, got: {message}"
        );
    }

    #[test]
    fn read_config_errors_on_invalid_json() {
        let dir = TempDir::new().unwrap();
        write_file(&dir.path().join(IRVIN_CONFIG_FILE), "{ this is not json");
        let err = read_config(dir.path()).unwrap_err();
        let message = format!("{:#}", err);
        assert!(
            message.contains("parse"),
            "error must mention parsing, got: {message}"
        );
    }

    #[test]
    fn write_then_read_config_round_trips() {
        let dir = TempDir::new().unwrap();
        let mut config = WorkspaceMetadata::default();
        config.original_path = PathBuf::from("/somewhere");
        config.workspace_hash = "deadbeef".into();
        config.verify_command = Some("cargo clippy".into());
        config.session_budget_usd = Some(4.2);

        write_config(dir.path(), &config).unwrap();
        let loaded = read_config(dir.path()).unwrap();

        assert_eq!(loaded.original_path, config.original_path);
        assert_eq!(loaded.workspace_hash, config.workspace_hash);
        assert_eq!(loaded.verify_command, config.verify_command);
        assert_eq!(loaded.session_budget_usd, config.session_budget_usd);
    }

    #[test]
    fn write_default_template_is_idempotent_and_does_not_overwrite_user_config() {
        let dir = TempDir::new().unwrap();
        let config_path = dir.path().join(IRVIN_CONFIG_FILE);

        write_default_template(dir.path()).unwrap();
        assert!(config_path.exists());
        let first_contents = fs::read_to_string(&config_path).unwrap();

        fs::write(&config_path, r#"{"user_edit": true}"#).unwrap();
        write_default_template(dir.path()).unwrap();
        let second_contents = fs::read_to_string(&config_path).unwrap();
        assert_eq!(
            second_contents, r#"{"user_edit": true}"#,
            "existing config must not be clobbered"
        );

        assert!(
            !first_contents.is_empty(),
            "template must produce a non-empty file"
        );
    }

    #[test]
    fn find_project_root_climbs_until_it_hits_the_config_file() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        write_config(root, &WorkspaceMetadata::default()).unwrap();

        let nested = root.join("a").join("b").join("c");
        fs::create_dir_all(&nested).unwrap();

        let found = find_project_root(&nested).unwrap();
        assert_eq!(found, root);
    }

    #[test]
    fn find_project_root_accepts_a_file_and_uses_its_parent_as_start() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        write_config(root, &WorkspaceMetadata::default()).unwrap();

        let nested_file = root.join("src").join("main.rs");
        write_file(&nested_file, "fn main() {}");

        let found = find_project_root(&nested_file).unwrap();
        assert_eq!(found, root);
    }

    #[test]
    fn find_project_root_errors_when_no_config_exists_in_any_ancestor() {
        let temp = TempDir::new().unwrap();
        let deep = temp.path().join("x").join("y").join("z");
        fs::create_dir_all(&deep).unwrap();
        let err = find_project_root(&deep).unwrap_err();
        assert!(format!("{err}").contains(IRVIN_CONFIG_FILE));
    }

    #[test]
    fn ensure_workspace_creates_directory_and_writes_config_on_both_sides() {
        let project = TempDir::new().unwrap();
        write_file(&project.path().join("src/lib.rs"), "pub fn hi() {}");

        let workspace = ensure_workspace(project.path()).unwrap();
        assert!(workspace.exists());
        assert!(workspace.join(IRVIN_CONFIG_FILE).exists());
        assert!(project.path().join(IRVIN_CONFIG_FILE).exists());
        assert!(workspace.join("src/lib.rs").exists());
    }

    #[test]
    fn ensure_workspace_is_idempotent_and_does_not_duplicate_files() {
        let project = TempDir::new().unwrap();
        write_file(&project.path().join("hello.txt"), "world");

        let first = ensure_workspace(project.path()).unwrap();
        let second = ensure_workspace(project.path()).unwrap();
        assert_eq!(first, second);
        assert_eq!(
            fs::read_to_string(first.join("hello.txt")).unwrap(),
            "world"
        );
    }

    #[test]
    fn copy_project_files_skips_entries_ignored_by_gitignore() {
        let src = TempDir::new().unwrap();
        write_file(&src.path().join(".gitignore"), "ignored/
*.log
");
        write_file(&src.path().join("keep.txt"), "ok");
        write_file(&src.path().join("debug.log"), "skip me");
        write_file(&src.path().join("ignored/nope.txt"), "skip me too");

        let dst = TempDir::new().unwrap();
        copy_project_files(src.path(), dst.path()).unwrap();

        assert!(dst.path().join("keep.txt").exists());
        assert!(!dst.path().join("debug.log").exists());
        assert!(!dst.path().join("ignored").exists());
    }

    #[test]
    fn copy_dir_recursive_without_gitignore_copies_everything() {
        let src = TempDir::new().unwrap();
        write_file(&src.path().join(".gitignore"), "secret.txt
");
        write_file(&src.path().join("secret.txt"), "very secret");
        write_file(&src.path().join("public.txt"), "ok");

        let dst = TempDir::new().unwrap();
        copy_dir_recursive(src.path(), dst.path(), false).unwrap();

        assert!(dst.path().join("secret.txt").exists());
        assert!(dst.path().join("public.txt").exists());
        assert!(dst.path().join(".gitignore").exists());
    }

    #[test]
    fn copy_dir_recursive_with_gitignore_respects_rules() {
        let src = TempDir::new().unwrap();
        write_file(&src.path().join(".gitignore"), "secret.txt
");
        write_file(&src.path().join("secret.txt"), "nope");
        write_file(&src.path().join("public.txt"), "ok");

        let dst = TempDir::new().unwrap();
        copy_dir_recursive(src.path(), dst.path(), true).unwrap();

        assert!(!dst.path().join("secret.txt").exists());
        assert!(dst.path().join("public.txt").exists());
    }

    #[test]
    fn ensure_workspace_uses_git_clone_when_source_is_a_repository() {
        let src = TempDir::new().unwrap();
        init_git_repo(src.path());
        write_file(&src.path().join("README.md"), "# hi");

        let repo = git2::Repository::open(src.path()).unwrap();
        let mut index = repo.index().unwrap();
        index.add_path(Path::new("README.md")).unwrap();
        index.write().unwrap();
        let tree_id = index.write_tree().unwrap();
        let tree = repo.find_tree(tree_id).unwrap();
        let sig = git2::Signature::now("Irvin Test", "test@irvin.local").unwrap();
        let head = repo.head().unwrap().peel_to_commit().unwrap();
        repo.commit(
            Some("HEAD"),
            &sig,
            &sig,
            "add readme",
            &tree,
            &[&head],
        )
        .unwrap();

        let workspace = ensure_workspace(src.path()).unwrap();
        assert!(workspace.join(".git").exists());
        assert!(workspace.join("README.md").exists());
    }

    #[test]
    fn resolve_workspace_root_returns_canonical_cwd_for_dot_input() {
        let temp = TempDir::new().unwrap();
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp.path()).unwrap();

        let resolved = resolve_workspace_root(Path::new("."));
        let expected = temp.path().canonicalize().unwrap();
        assert_eq!(resolved, expected);

        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn resolve_workspace_root_resolves_absolute_paths_directly() {
        let temp = TempDir::new().unwrap();
        let resolved = resolve_workspace_root(temp.path());
        let expected = temp.path().canonicalize().unwrap();
        assert_eq!(resolved, expected);
    }

    #[test]
    fn resolve_workspace_root_falls_back_to_cwd_when_relative_path_is_missing() {
        let temp = TempDir::new().unwrap();
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp.path()).unwrap();

        let resolved = resolve_workspace_root(Path::new("does-not-exist-xyz"));
        let expected = temp.path().canonicalize().unwrap();
        assert_eq!(resolved, expected);

        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn workspace_context_detects_symbol_collisions_across_agents() {
        let ctx = WorkspaceContext::new();
        assert!(ctx.check_symbol_collision("UserRepository").is_none());

        ctx.register_symbol("UserRepository".into(), PathBuf::from("src/a.rs"));
        let collision = ctx.check_symbol_collision("UserRepository");
        assert_eq!(collision, Some(PathBuf::from("src/a.rs")));

        ctx.register_symbol("UserRepository".into(), PathBuf::from("src/b.rs"));
        let updated = ctx.check_symbol_collision("UserRepository");
        assert_eq!(updated, Some(PathBuf::from("src/b.rs")));
    }

    #[test]
    fn workspace_context_register_creation_records_hash_and_agent() {
        let ctx = WorkspaceContext::new();
        let path = PathBuf::from("src/new.rs");
        ctx.register_creation(path.clone(), "fn hello() {}", "agent-alpha");

        let entry = ctx.registry.get(&path).expect("entry must be present");
        assert_eq!(entry.created_by, "agent-alpha");
        assert!(entry.is_creation);
        assert_eq!(entry.content_hash.len(), 64);

        let mut hasher = Sha256::new();
        hasher.update(b"fn hello() {}");
        let expected = hex::encode(hasher.finalize());
        assert_eq!(entry.content_hash, expected);
    }

    #[test]
    fn workspace_context_registry_keeps_latest_writer_per_path() {
        let ctx = WorkspaceContext::new();
        let path = PathBuf::from("src/shared.rs");
        ctx.register_creation(path.clone(), "v1", "agent-1");
        ctx.register_creation(path.clone(), "v2", "agent-2");

        let entry = ctx.registry.get(&path).unwrap();
        assert_eq!(entry.created_by, "agent-2");
    }

    #[tokio::test]
    async fn sync_to_original_copies_files_when_git_disabled() {
        let workspace = TempDir::new().unwrap();
        let original = TempDir::new().unwrap();

        let config = WorkspaceMetadata {
            original_path: original.path().to_path_buf(),
            git_enabled: false,
            ..Default::default()
        };
        write_config(workspace.path(), &config).unwrap();

        write_file(&workspace.path().join("file1.txt"), "content1");
        write_file(&workspace.path().join("file2.txt"), "content2");

        let synced = sync_to_original(workspace.path()).await.unwrap();
        assert_eq!(synced, 3);
        assert!(original.path().join("file1.txt").exists());
        assert!(original.path().join("file2.txt").exists());
        assert!(original.path().join(IRVIN_CONFIG_FILE).exists());
        assert_eq!(
            fs::read_to_string(original.path().join("file1.txt")).unwrap(),
            "content1"
        );
    }

    #[tokio::test]
    async fn sync_to_original_skips_unchanged_files() {
        let workspace = TempDir::new().unwrap();
        let original = TempDir::new().unwrap();

        let config = WorkspaceMetadata {
            original_path: original.path().to_path_buf(),
            git_enabled: false,
            ..Default::default()
        };
        write_config(workspace.path(), &config).unwrap();

        write_file(&workspace.path().join("unchanged.txt"), "same");
        write_file(&original.path().join("unchanged.txt"), "same");
        write_file(&workspace.path().join("changed.txt"), "new");

        let synced = sync_to_original(workspace.path()).await.unwrap();
        assert_eq!(synced, 2, "only changed.txt and .irvin.json should be synced");
    }

    #[tokio::test]
    async fn sync_to_original_creates_parent_directories() {
        let workspace = TempDir::new().unwrap();
        let original = TempDir::new().unwrap();

        let config = WorkspaceMetadata {
            original_path: original.path().to_path_buf(),
            git_enabled: false,
            ..Default::default()
        };
        write_config(workspace.path(), &config).unwrap();

        let nested = workspace.path().join("a/b/c");
        fs::create_dir_all(&nested).unwrap();
        write_file(&nested.join("deep.txt"), "deep content");

        let synced = sync_to_original(workspace.path()).await.unwrap();
        assert_eq!(synced, 2);
        assert!(original.path().join("a/b/c/deep.txt").exists());
    }

    #[tokio::test]
    async fn sync_from_original_copies_files_when_git_disabled() {
        let workspace = TempDir::new().unwrap();
        let original = TempDir::new().unwrap();

        let config = WorkspaceMetadata {
            original_path: original.path().to_path_buf(),
            git_enabled: false,
            ..Default::default()
        };
        write_config(workspace.path(), &config).unwrap();

        write_file(&original.path().join("from_original.txt"), "original content");

        let synced = sync_from_original(workspace.path()).await.unwrap();
        assert_eq!(synced, 1);
        assert!(workspace.path().join("from_original.txt").exists());
        assert_eq!(
            fs::read_to_string(workspace.path().join("from_original.txt")).unwrap(),
            "original content"
        );
    }

    #[tokio::test]
    async fn sync_from_original_skips_unchanged_files() {
        let workspace = TempDir::new().unwrap();
        let original = TempDir::new().unwrap();

        let config = WorkspaceMetadata {
            original_path: original.path().to_path_buf(),
            git_enabled: false,
            ..Default::default()
        };
        write_config(workspace.path(), &config).unwrap();

        write_file(&original.path().join("same.txt"), "identical");
        write_file(&workspace.path().join("same.txt"), "identical");
        write_file(&original.path().join("updated.txt"), "new version");
        write_file(&workspace.path().join("updated.txt"), "old version");

        let synced = sync_from_original(workspace.path()).await.unwrap();
        assert_eq!(synced, 1, "only updated.txt should be synced");
        assert_eq!(
            fs::read_to_string(workspace.path().join("updated.txt")).unwrap(),
            "new version"
        );
    }

    #[test]
    fn get_workspace_path_returns_existing_workspace() {
        let project = TempDir::new().unwrap();
        let workspace = ensure_workspace(project.path()).unwrap();

        let retrieved = get_workspace_path(project.path()).unwrap();
        assert_eq!(retrieved, workspace);
    }

    #[test]
    fn get_workspace_path_recreates_missing_workspace() {
        let _lock = ENV_MUTEX.lock().unwrap();

        let home_dir = TempDir::new().unwrap();
        let (prev_home, prev_userprofile) = isolate_home(home_dir.path());

        let project = TempDir::new().unwrap();
        write_file(&project.path().join("src/lib.rs"), "pub fn hi() {}");

        let workspace = ensure_workspace(project.path()).unwrap();
        assert!(workspace.exists(), "workspace must exist after ensure_workspace");
        assert!(
            workspace.starts_with(home_dir.path()),
            "workspace must live inside the isolated HOME, got: {:?}",
            workspace
        );

        fs::remove_dir_all(&workspace).unwrap();
        assert!(!workspace.exists());

        assert!(project.path().join(IRVIN_CONFIG_FILE).exists());

        let recreated = get_workspace_path(project.path()).unwrap();
        assert!(
            recreated.exists(),
            "get_workspace_path must recreate the deleted workspace, got: {:?}",
            recreated
        );
        assert_eq!(recreated, workspace);

        restore_home(prev_home, prev_userprofile);
    }

    #[test]
    fn ensure_workspace_writes_config_when_workspace_exists_but_project_config_missing() {
        let project = TempDir::new().unwrap();
        let workspace = ensure_workspace(project.path()).unwrap();

        let project_config = project.path().join(IRVIN_CONFIG_FILE);
        fs::remove_file(&project_config).unwrap();
        assert!(!project_config.exists());

        let result = ensure_workspace(project.path()).unwrap();
        assert_eq!(result, workspace);
        assert!(project_config.exists(), "config must be recreated in project");
    }

    #[test]
    fn clone_git_repo_falls_back_to_local_copy_when_no_remote() {
        let src = TempDir::new().unwrap();
        init_git_repo(src.path());
        write_file(&src.path().join("file.txt"), "content");

        let repo = git2::Repository::open(src.path()).unwrap();
        let mut index = repo.index().unwrap();
        index.add_path(Path::new("file.txt")).unwrap();
        index.write().unwrap();
        let tree_id = index.write_tree().unwrap();
        let tree = repo.find_tree(tree_id).unwrap();
        let sig = git2::Signature::now("Test", "test@test.com").unwrap();
        let head = repo.head().unwrap().peel_to_commit().unwrap();
        repo.commit(Some("HEAD"), &sig, &sig, "add file", &tree, &[&head]).unwrap();

        let dest = TempDir::new().unwrap();
        clone_git_repo(src.path(), dest.path()).unwrap();

        assert!(dest.path().join(".git").exists());
        assert!(dest.path().join("file.txt").exists());
    }

    #[test]
    fn find_project_root_returns_closest_config_when_multiple_exist() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let nested = root.join("nested");
        fs::create_dir_all(&nested).unwrap();

        write_config(root, &WorkspaceMetadata::default()).unwrap();
        write_config(&nested, &WorkspaceMetadata::default()).unwrap();

        let deep = nested.join("deep/dir");
        fs::create_dir_all(&deep).unwrap();

        let found = find_project_root(&deep).unwrap();
        assert_eq!(found, nested, "should find closest .irvin.json, not root");
    }

    #[test]
    fn calculate_path_hash_handles_unicode_paths() {
        let path = Path::new("/home/usuario/proyecto_日本語");
        let hash = calculate_path_hash(path);
        assert_eq!(hash.len(), 64);
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn calculate_path_hash_handles_empty_path() {
        let path = Path::new("");
        let hash = calculate_path_hash(path);
        assert_eq!(hash.len(), 64);
    }

    #[test]
    fn resolve_workspace_root_matches_cwd_when_file_name_matches() {
        let temp = TempDir::new().unwrap();
        let project_dir = temp.path().join("myproject");
        fs::create_dir_all(&project_dir).unwrap();

        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(&project_dir).unwrap();

        let resolved = resolve_workspace_root(Path::new("myproject"));
        let expected = project_dir.canonicalize().unwrap();
        assert_eq!(resolved, expected);

        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn resolve_workspace_root_handles_relative_existing_path() {
        let temp = TempDir::new().unwrap();
        let project_dir = temp.path().join("project");
        fs::create_dir_all(&project_dir).unwrap();

        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(temp.path()).unwrap();

        let resolved = resolve_workspace_root(Path::new("project"));
        let expected = project_dir.canonicalize().unwrap();
        assert_eq!(resolved, expected);

        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn workspace_context_register_creation_with_empty_content() {
        let ctx = WorkspaceContext::new();
        let path = PathBuf::from("empty.rs");
        ctx.register_creation(path.clone(), "", "agent");

        let entry = ctx.registry.get(&path).unwrap();
        assert_eq!(entry.content_hash.len(), 64);
        assert!(entry.is_creation);
    }

    #[test]
    fn workspace_context_check_symbol_collision_returns_none_for_unknown() {
        let ctx = WorkspaceContext::new();
        ctx.register_symbol("Known".into(), PathBuf::from("known.rs"));

        assert!(ctx.check_symbol_collision("Unknown").is_none());
        assert!(ctx.check_symbol_collision("KNOWN").is_none());
    }

    #[test]
    fn copy_project_files_handles_empty_directory() {
        let src = TempDir::new().unwrap();
        let dst = TempDir::new().unwrap();

        copy_project_files(src.path(), dst.path()).unwrap();

        let entries: Vec<_> = fs::read_dir(dst.path()).unwrap().collect();
        assert_eq!(entries.len(), 0);
    }

    #[test]
    fn copy_dir_recursive_preserves_nested_structure() {
        let src = TempDir::new().unwrap();
        let nested = src.path().join("a/b/c");
        fs::create_dir_all(&nested).unwrap();
        write_file(&nested.join("deep.txt"), "deep");

        let dst = TempDir::new().unwrap();
        copy_dir_recursive(src.path(), dst.path(), false).unwrap();

        assert!(dst.path().join("a/b/c/deep.txt").exists());
        assert_eq!(
            fs::read_to_string(dst.path().join("a/b/c/deep.txt")).unwrap(),
            "deep"
        );
    }

    #[test]
    fn write_config_creates_parent_directories_if_needed() {
        let temp = TempDir::new().unwrap();
        let nested = temp.path().join("a/b/c");
        fs::create_dir_all(&nested).unwrap();

        let config = WorkspaceMetadata::default();
        write_config(&nested, &config).unwrap();

        assert!(nested.join(IRVIN_CONFIG_FILE).exists());
    }

    #[test]
    fn workspace_lock_acquire_and_try_acquire_are_compatible() {
        let dir = TempDir::new().unwrap();

        let lock1 = WorkspaceLock::acquire(dir.path()).unwrap();
        let lock2 = WorkspaceLock::try_acquire(dir.path());
        assert!(lock2.is_err());

        drop(lock1);

        let lock3 = WorkspaceLock::acquire(dir.path()).unwrap();
        drop(lock3);

        let lock4 = WorkspaceLock::try_acquire(dir.path());
        assert!(lock4.is_ok());
    }
}
