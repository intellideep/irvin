# Git

The Git API wraps every version control operation your agents and loops need. It runs on a dedicated blocking thread pool so synchronous `git2` calls never starve the async runtime.

You use it to inspect what changed, commit agent edits, push branches to remotes, and roll back bad iterations.

## Quickstart

Open a session, check the repository state, and commit any pending work.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        status = await session.git.status()
        print(f"Branch: {status.branch}")
        print(f"Clean: {status.is_clean}")

        if status.has_changes:
            oid = await session.git.commit("Apply agent fixes to auth module")
            print(f"Committed: {oid[:8]}")

asyncio.run(main())
```

The engine resolves the workspace root automatically. Every path you pass to Git methods is relative to that root.

## Repository state

`status()` returns a `GitStatus` dataclass with everything you need to decide what to do next.

```python
async with irvin_session() as session:
    status = await session.git.status()

    print(f"On branch: {status.branch}")
    print(f"Total changes: {status.total_changes}")

    for f in status.modified:
        print(f"  M {f}")
    for f in status.untracked:
        print(f"  ?? {f}")
    for f in status.staged:
        print(f"  A {f}")
```

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `branch` | `str` | Current branch name. |
| `is_clean` | `bool` | `True` when nothing has changed. |
| `has_changes` | `bool` *(property)* | `True` when any file is modified, untracked, or staged. |
| `modified` | `list[str]` | Files changed since the last commit. |
| `untracked` | `list[str]` | New files Git does not know about yet. |
| `staged` | `list[str]` | Files already added to the index. |
| `total_changes` | `int` *(property)* | Sum of modified + untracked + staged. |

## Viewing changes

`diff()` returns a unified diff string. Pass a file path to scope the output, or flip `staged=True` to see what is about to commit.

```python
async with irvin_session() as session:
    # Everything changed since HEAD
    full_diff = await session.git.diff()
    print(full_diff)

    # Only one file
    auth_diff = await session.git.diff("src/auth.py")

    # What is staged for the next commit
    staged_diff = await session.git.diff(staged=True)
```

Empty output means nothing changed. The format follows standard unified diff with `---`/`+++` headers and `@@` hunk markers, so you can pipe it straight into `patch` or feed it to an LLM.

## Committing

`commit()` stages every modified, new, and deleted file, then creates a commit with your message. It returns the full 40-character OID.

```python
async with irvin_session() as session:
    oid = await session.git.commit("Refactor JWT validation into its own module")
    print(f"Created commit: {oid}")
```

> 🟡 **Warning:** `commit()` stages everything. If you only want to commit a subset of files, stage them manually with a sandbox shell command first, then call `commit()`.

Empty or whitespace-only messages raise `IrvinValidationError` before touching the repository.

## Browsing history

`log()` returns the most recent commits as a list of `CommitInfo` objects, newest first.

```python
async with irvin_session() as session:
    commits = await session.git.log(max_commits=5)

    for c in commits:
        print(f"{c.short_hash}  {c.author}  {c.summary}")
```

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `hash` | `str` | Full 40-character SHA. |
| `short_hash` | `str` *(property)* | First 8 characters (conventional short form). |
| `message` | `str` | Full commit message, newlines preserved. |
| `summary` | `str` *(property)* | First line of the message, trimmed. |
| `author` | `str` | Author name from Git config. |
| `date` | `str` | Formatted commit date. |

## Undoing commits

Two modes cover the common recovery paths after a bad agent iteration.

### Soft reset (safe)

Moves `HEAD` to the parent commit but keeps every change in the staging area. You can inspect, edit, and recommit.

```python
async with irvin_session() as session:
    result = await session.git.undo_soft()
    print(result["action"])  # "undo_soft"
```

### Hard reset (destructive)

Moves `HEAD` to the parent and discards all uncommitted changes. There is no undo for a hard reset.

```python
async with irvin_session() as session:
    result = await session.git.undo_hard()
    if result.get("warning"):
        print(result["warning"])
```

> 🔴 **Danger:** `undo_hard()` permanently deletes uncommitted work. Always check `status().is_clean` first, or use `undo_soft()` when in doubt.

Both methods return a dictionary with `success`, `action`, `branch`, `has_commits`, and an optional `warning`. They raise `IrvinBaseError` when there is no parent commit to reset to (initial commit of a fresh repo).

## Remote operations

### Push

Push the current branch to a remote. Branch auto-detection kicks in when you omit the `branch` argument.

```python
async with irvin_session() as session:
    # Push current branch to origin
    success = await session.git.push()

    # Push a specific branch explicitly
    success = await session.git.push(
        remote="origin",
        branch="feature/auth-refactor",
    )
```

The engine uses the system's configured Git credentials. It tries SSH authentication first (via `ssh-agent` or local keys) and falls back to HTTPS credential helpers if configured in your environment.

### Fetch

Download objects and refs from a remote without merging them. This updates your remote-tracking branches like `origin/main`.

```python
async with irvin_session() as session:
    success = await session.git.fetch(remote="origin")
```

## Common errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: commit message cannot be empty` | Passed `""` or whitespace to `commit()`. | Provide a meaningful commit message. |
| `IrvinValidationError: remote cannot be empty` | Passed `""` to `push()` or `fetch()`. | Use `"origin"` or a configured remote name. |
| `IrvinValidationError: Could not detect current branch` | Auto-detection failed on `push()`. | Pass `branch="your-branch"` explicitly. |
| `IrvinBaseError: not a git repository` | Workspace has no `.git` directory. | Run `git init` in the workspace root first. |
| `IrvinBaseError: push rejected by server` | Remote has diverged or branch protection blocked it. | Fetch, rebase or merge, then push again. |

## Full reference

```python
class GitAPI:
    async def status(self) -> GitStatus: ...
    
    async def diff(
        self,
        file_path: str | None = None,
        staged: bool = False,
    ) -> str: ...
    
    async def commit(self, message: str) -> str: ...
    
    async def log(self, max_commits: int = 20) -> list[CommitInfo]: ...
    
    async def undo_soft(self) -> dict[str, Any]: ...
    
    async def undo_hard(self) -> dict[str, Any]: ...
    
    async def push(
        self,
        remote: str = "origin",
        branch: str | None = None,
    ) -> bool: ...
    
    async def fetch(self, remote: str = "origin") -> bool: ...

@dataclass
class GitStatus:
    branch: str
    is_clean: bool
    modified: list[str]
    untracked: list[str]
    staged: list[str]
    
    @property
    def has_changes(self) -> bool: ...
    
    @property
    def total_changes(self) -> int: ...

@dataclass
class CommitInfo:
    hash: str
    message: str
    author: str
    date: str
    
    @property
    def short_hash(self) -> str: ...
    
    @property
    def summary(self) -> str: ...
```

## Production checklist

Before shipping autonomous loops that commit and push, verify:

* [ ] You check `status().has_changes` before calling `commit()` to avoid empty-commit errors.
* [ ] You use `undo_soft()` in loop error handlers so failed iterations leave changes staged for inspection.
* [ ] You ensure SSH keys or Git credential helpers are properly configured in your CI/CD environment for `push()` to succeed.
* [ ] You call `fetch()` before `push()` when multiple agents work on the same remote branch.
* [ ] You never call `undo_hard()` without a human confirmation step in production workflows.
* [ ] You wrap remote operations in retry logic catching `IrvinNetworkError` for transient connectivity issues.

## What to read next

* [Loops](loops.md): See how autonomous loops use `undo_soft()` to roll back failed iterations automatically.
* [Sandbox](sandbox.md): Run `git` shell commands inside the isolated sandbox when you need low-level Git operations.
* [Changelog](changelog.md): Every `commit()` feeds the changelog, which auto-generates impact narratives for each change.
* [GitHub API](github.md): Open pull requests and post review comments after pushing a branch.
