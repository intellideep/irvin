//! The workspace crate manages the relationship between the project the user
//! is editing and the isolated copy that Irvin mutates while a plan, a loop
//! or a swarm is running. Every initialised project carries a `.irvin.json`
//! at its root describing where the original sources live, which verification
//! command to invoke, whether Git operations are enabled and any per-project
//! overrides such as the Redis URL, the session budget or the subsystem
//! configuration. The crate reads and writes that file, derives a
//! deterministic SHA-256 hash from the canonicalised project path and uses
//! that hash as the name of the workspace directory under `~/.irvin/projects`.
//!
//! Isolation is the second responsibility of the crate. `ensure_workspace`
//! materialises a full copy of the project, either by cloning the configured
//! Git remote when one is available or by walking the source tree honouring
//! `.gitignore`, the global Git excludes and `.git/info/exclude`. Once the
//! workspace exists, `sync_to_original` and `sync_from_original` move
//! changes in either direction, preferring a `git push` or a `git
//! pull --rebase` against an anonymous local remote when both sides are Git
//! repositories and falling back to a file-level diff-and-copy otherwise.
//!
//! The third responsibility is concurrency. `WorkspaceLock` wraps an
//! exclusive `flock` on `.irvin.lock` so that two Irvin processes never edit
//! the same workspace at the same time, and `WorkspaceContext` is a
//! lock-free registry shared by every agent of a single orchestration to
//! detect file-creation collisions and symbol redefinitions before they
//! reach the semantic merger. `resolve_workspace_root` rounds out the
//! public surface with the path-resolution rules required by the Docker
//! image shipped with Irvin, where `IRVIN_PROJECT_PATH` is set to `.` and
//! the current working directory already points at the mounted workspace.

pub mod workspace;

pub use workspace::IRVIN_CONFIG_FILE;

pub use workspace::{
    FileRegistryEntry, WorkspaceContext, WorkspaceLock, WorkspaceMetadata,
};

pub use workspace::{
    calculate_path_hash, detect_verify_command, find_project_root,
    get_irvin_dir, get_projects_dir, get_workspace_path, read_config,
    resolve_workspace_root, write_config, write_default_template,
};

pub use workspace::{copy_project_files, copy_dir_recursive, ensure_workspace};

pub use workspace::{sync_from_original, sync_to_original};
