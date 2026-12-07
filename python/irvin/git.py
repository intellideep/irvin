"""Git API for version control operations.

This module provides a high-level Python interface to Git operations through
the underlying Rust GitTools implementation. It supports repository status
queries, unified diffs, commits, history logs, undo operations, and remote
synchronization with push and fetch commands.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Union

from ._json import safe_json_parse
from .exceptions import IrvinValidationError

if TYPE_CHECKING:
    from .irvin_core import GitTools


@dataclass
class GitStatus:
    """Git repository status information.

    Contains the current branch name, whether the working directory is clean,
    and lists of modified, untracked, and staged files. This dataclass provides
    a structured view of the repository state for programmatic inspection.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    branch: str = "unknown"
    is_clean: bool = True
    modified: list[str] = field(default_factory=list)
    untracked: list[str] = field(default_factory=list)
    staged: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GitStatus:
        """Construct GitStatus from dictionary.

        Args:
            data: Dictionary from JSON response.

        Returns:
            Populated GitStatus instance.
        """
        return cls(
            branch=data.get("branch", "unknown"),
            is_clean=data.get("is_clean", True),
            modified=list(data.get("modified", [])),
            untracked=list(data.get("untracked", [])),
            staged=list(data.get("staged", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of the status.
        """
        return {
            "branch": self.branch,
            "is_clean": self.is_clean,
            "modified": list(self.modified),
            "untracked": list(self.untracked),
            "staged": list(self.staged),
        }

    @property
    def has_changes(self) -> bool:
        """Check if there are any uncommitted changes.

        Returns True if there are modified, untracked, or staged files.
        """
        return bool(self.modified or self.untracked or self.staged)

    @property
    def total_changes(self) -> int:
        """Count total number of changed files.

        Returns the sum of modified, untracked, and staged file counts.
        """
        return len(self.modified) + len(self.untracked) + len(self.staged)


@dataclass
class CommitInfo:
    """Information about a Git commit.

    Contains the commit hash, message, author name, and date. This dataclass
    provides a structured representation of commit metadata for display and
    programmatic processing.

    Use `.to_dict()` if you need the raw dictionary form.
    """

    hash: str
    message: str
    author: str
    date: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CommitInfo:
        """Construct CommitInfo from dictionary.

        Args:
            data: Dictionary from JSON response.

        Returns:
            Populated CommitInfo instance.
        """
        return cls(
            hash=str(data.get("hash", "")),
            message=str(data.get("message", "")),
            author=str(data.get("author", "")),
            date=str(data.get("date", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of the commit.
        """
        return {
            "hash": self.hash,
            "message": self.message,
            "author": self.author,
            "date": self.date,
        }

    @property
    def short_hash(self) -> str:
        """Return the first 8 characters of the commit hash.

        This is the conventional short form used in Git output.
        """
        return self.hash[:8] if len(self.hash) >= 8 else self.hash

    @property
    def summary(self) -> str:
        """Return the first line of the commit message.

        Strips leading and trailing whitespace from the first line.
        """
        first_line = self.message.split("\n", 1)[0]
        return first_line.strip()


def _coerce_commit_list(raw: Union[list[Any], dict[str, Any], str, Any]) -> list[dict[str, Any]]:
    """Normalize the Rust FFI log() return value into a list of commit dicts.

    The Rust ``GitTools::log`` method returns a ``PyList`` of dictionaries
    directly, without wrapping it in an outer object. However, the generic
    JSON parsing layer may wrap non-dict payloads under a ``raw`` key when
    the result arrives as a JSON string. This helper tolerates all three
    shapes: a raw Python list, a dict with a ``commits`` or ``raw`` key,
    or a JSON string encoding either of those.
    """
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]

    if isinstance(raw, str):
        parsed = safe_json_parse(raw, context="git log")
        return _coerce_commit_list(parsed)

    if isinstance(raw, dict):
        for key in ("commits", "raw", "entries"):
            value = raw.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return []

    return []


class GitAPI:
    """High-level API for Git version control operations.

    This class wraps the underlying Rust GitTools implementation to provide
    Pythonic access to Git operations including repository status queries,
    unified diffs, commits, history logs, undo operations, and remote
    synchronization.

    All methods are asynchronous and return structured Python objects rather
    than raw JSON strings. Error handling is performed at the Python level
    with appropriate exception types for validation and internal errors.

    Example usage demonstrates retrieving repository status, viewing diffs,
    creating commits, and pushing changes to a remote repository.

    Use `.to_dict()` on any returned object if you need the raw dictionary form.
    """

    __slots__ = ("_git",)

    def __init__(self, git_tools: GitTools) -> None:
        """Initialize GitAPI with GitTools reference.

        The git_tools parameter provides access to the underlying Rust
        Git implementation through the FFI boundary.
        """
        self._git = git_tools

    async def status(self) -> GitStatus:
        """Get the current Git repository status.

        Returns a GitStatus object containing the current branch name,
        whether the working directory is clean, and lists of modified,
        untracked, and staged files. This information is useful for
        determining what changes exist before committing or pushing.

        The status query is performed asynchronously and returns immediately
        with the current repository state. Raises IrvinInternalError if the
        status query fails or returns invalid JSON.
        """
        status_json = await self._git.status()
        data = safe_json_parse(status_json, context="git status")
        if isinstance(data, dict):
            return GitStatus.from_dict(data)
        return GitStatus()

    async def diff(
        self,
        file_path: Optional[str] = None,
        staged: bool = False,
    ) -> str:
        """Get unified diff for changes.

        Returns a unified diff string showing the differences between the
        current working directory and the last commit. When file_path is
        provided, only changes to that specific file are shown. When staged
        is True, shows differences between staged changes and the last commit.

        The diff format follows the standard unified diff specification with
        --- and +++ headers, @@ hunk markers, and + or - prefixes for added
        and removed lines. Returns an empty string if there are no changes.

        Raises IrvinValidationError if file_path is provided but empty.
        """
        if file_path is not None and not file_path.strip():
            raise IrvinValidationError("file_path cannot be empty when provided")

        result = await self._git.diff(file_path, staged)
        if isinstance(result, str):
            return result
        return str(result) if result is not None else ""

    async def commit(self, message: str) -> str:
        """Stage all changes and create a commit.

        Stages all modified and untracked files in the working directory,
        then creates a new commit with the provided message. Returns the
        OID (object identifier) hash of the created commit.

        The message parameter must be a non-empty string. Empty or whitespace-only
        messages are rejected with IrvinValidationError. The commit is created
        with the current user's Git configuration for author and committer.

        Returns the full 40-character commit hash as a string. Raises
        IrvinInternalError if the commit operation fails.
        """
        if not message or not message.strip():
            raise IrvinValidationError("commit message cannot be empty")

        result = await self._git.commit(message)
        if isinstance(result, str):
            return result
        return str(result) if result is not None else ""

    async def log(self, max_commits: int = 20) -> list[CommitInfo]:
        """Get commit history log.

        Returns a list of CommitInfo objects representing the most recent
        commits in the current branch. Commits are sorted by date with the
        newest commit first. The max_commits parameter limits the number of
        commits returned, defaulting to 20.

        Each CommitInfo contains the commit hash, full message, author name,
        and date. The date format follows the Git log output convention.

        The Rust FFI returns the commit list directly as a PyList (not wrapped
        in an outer dictionary), so this method handles both the direct list
        shape and any legacy wrapped shapes transparently.

        Raises IrvinValidationError if max_commits is less than 1. Raises
        IrvinInternalError if the log query fails or returns invalid JSON.
        """
        if max_commits < 1:
            raise IrvinValidationError("max_commits must be at least 1")

        log_json = await self._git.log(max_commits)
        commits_data = _coerce_commit_list(log_json)
        return [CommitInfo.from_dict(c) for c in commits_data]

    async def undo_soft(self) -> dict[str, Any]:
        """Undo the last commit with soft reset.

        Performs a git reset --soft to the parent of the current HEAD commit.
        This keeps all changes from the undone commit in the staging area,
        allowing you to modify and recommit them.

        Returns a dictionary containing success status, the action taken,
        the current branch name, and a has_commits flag indicating whether
        the repository still has commits after the undo.

        Raises IrvinInternalError if the undo operation fails or returns
        invalid JSON.
        """
        result_json = await self._git.undo_soft()
        parsed = safe_json_parse(result_json, context="git undo_soft")
        if isinstance(parsed, dict):
            return parsed
        return {"raw": parsed}

    async def undo_hard(self) -> dict[str, Any]:
        """Undo the last commit with hard reset.

        Performs a git reset --hard to the parent of the current HEAD commit.
        This discards all changes from the undone commit and any unstaged
        changes in the working directory. Use with caution as this operation
        cannot be easily reversed.

        Returns a dictionary containing success status, the action taken,
        the current branch name, a has_commits flag, and a warning message
        about discarded changes.

        Raises IrvinInternalError if the undo operation fails or returns
        invalid JSON.
        """
        result_json = await self._git.undo_hard()
        parsed = safe_json_parse(result_json, context="git undo_hard")
        if isinstance(parsed, dict):
            return parsed
        return {"raw": parsed}

    async def push(
        self,
        remote: str = "origin",
        branch: Optional[str] = None,
    ) -> bool:
        """Push current branch to remote repository.

        Pushes the specified branch to the remote repository. When branch is
        None, automatically detects the current branch from the repository
        status. The remote parameter defaults to "origin" but can be any
        configured remote name.

        Returns True if the push succeeded, False otherwise. Raises
        IrvinValidationError if remote is empty or if branch detection fails
        when branch is None.
        """
        if not remote or not remote.strip():
            raise IrvinValidationError("remote cannot be empty")

        effective_branch = branch
        if effective_branch is None:
            status = await self.status()
            effective_branch = status.branch
            if not effective_branch or effective_branch == "unknown":
                raise IrvinValidationError(
                    "Could not detect current branch for push"
                )

        result = await self._git.push(remote, effective_branch)
        return bool(result)

    async def fetch(self, remote: str = "origin") -> bool:
        """Fetch from remote repository.

        Downloads objects and refs from the specified remote repository without
        merging them into the current branch. This updates the remote-tracking
        branches (e.g., origin/main) with the latest changes from the remote.

        The remote parameter defaults to "origin" but can be any configured
        remote name. Returns True if the fetch succeeded, False otherwise.

        Raises IrvinValidationError if remote is empty.
        """
        if not remote or not remote.strip():
            raise IrvinValidationError("remote cannot be empty")

        result = await self._git.fetch(remote)
        return bool(result)
