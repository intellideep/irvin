"""GitHub API for pull request management and App authentication.

This module provides a high-level Python interface to GitHub operations
through the underlying Rust GitHubTools implementation. It supports
GitHub App authentication using OS Keychain storage, pull request
creation and management, and comment posting.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from ._json import safe_json_dict as _safe_json_parse, safe_json_parse
from .exceptions import IrvinValidationError

if TYPE_CHECKING:
    from .irvin_core import GitHubTools


class PullRequestState(str, Enum):
    """Pull request state filter values."""

    OPEN = "open"
    CLOSED = "closed"
    MERGED = "merged"

    @classmethod
    def from_string(cls, value: Optional[str]) -> Optional[str]:
        """Convert string to valid state value or None.

        Args:
            value: State string (case-insensitive) or None.

        Returns:
            Normalized state string or None if value is None.

        Raises:
            ValueError: If value is not a recognized state.
        """
        if value is None:
            return None

        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member.value

        valid = ", ".join(f"'{m.value}'" for m in cls)
        raise ValueError(
            f"Invalid pull request state: '{value}'. Valid states: {valid}"
        )


@dataclass
class PullRequest:
    """Represents a GitHub pull request with metadata."""

    number: int
    title: str
    body: Optional[str]
    state: str
    html_url: str
    created_at: str
    updated_at: str
    head_branch: str
    base_branch: str
    author: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PullRequest:
        """Construct PullRequest from dictionary.

        Args:
            data: Dictionary from JSON response.

        Returns:
            Populated PullRequest instance.
        """
        return cls(
            number=data.get("number", 0),
            title=data.get("title", ""),
            body=data.get("body"),
            state=data.get("state", "unknown"),
            html_url=data.get("html_url", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            head_branch=data.get("head_branch", ""),
            base_branch=data.get("base_branch", ""),
            author=data.get("author", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of the pull request.
        """
        return {
            "number": self.number,
            "title": self.title,
            "body": self.body,
            "state": self.state,
            "html_url": self.html_url,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "head_branch": self.head_branch,
            "base_branch": self.base_branch,
            "author": self.author,
        }

    @property
    def is_open(self) -> bool:
        """Check if the pull request is currently open."""
        return self.state == "open"

    @property
    def is_merged(self) -> bool:
        """Check if the pull request has been merged."""
        return self.state == "merged"


@dataclass
class PullRequestComment:
    """Represents a comment on a GitHub pull request or issue."""

    id: int
    body: str
    author: str
    created_at: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PullRequestComment:
        """Construct PullRequestComment from dictionary.

        Args:
            data: Dictionary from JSON response.

        Returns:
            Populated PullRequestComment instance.
        """
        return cls(
            id=data.get("id", 0),
            body=data.get("body", ""),
            author=data.get("author", ""),
            created_at=data.get("created_at", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of the comment.
        """
        return {
            "id": self.id,
            "body": self.body,
            "author": self.author,
            "created_at": self.created_at,
        }


class GitHubAPI:
    """High-level API for GitHub operations with App authentication.

    This class wraps the underlying Rust GitHubTools implementation to provide
    Pythonic access to GitHub App authentication, pull request management,
    and comment posting. All credentials are stored securely in the OS
    Keychain using the keyring crate.

    GitHub App authentication is used instead of personal access tokens,
    providing bot-level identity for all operations. The App ID, Installation
    ID, and Private Key are stored as separate keychain entries.

    Use `.to_dict()` on any returned object if you need the raw dictionary form.
    """

    __slots__ = ("_tools",)

    def __init__(self, github_tools: GitHubTools) -> None:
        """Initialize GitHubAPI with GitHubTools reference.

        The github_tools parameter provides access to the underlying Rust
        GitHub implementation through the FFI boundary.
        """
        self._tools = github_tools

    def save_app_credentials(
        self,
        app_id: str,
        installation_id: str,
        private_key: str,
    ) -> dict[str, bool]:
        """Save GitHub App credentials to OS Keychain.

        Stores the App ID, Installation ID, and Private Key as separate
        entries in the OS Keychain for secure persistence. These credentials
        are used to generate JWT tokens for GitHub App authentication.

        The app_id and installation_id must be numeric strings. The private_key
        must be a valid PEM-encoded RSA private key.

        Returns a dictionary with a success key indicating whether the
        operation completed successfully. Raises IrvinValidationError if
        any parameter is empty or malformed.
        """
        if not app_id or not app_id.strip():
            raise IrvinValidationError("app_id cannot be empty")

        if not installation_id or not installation_id.strip():
            raise IrvinValidationError("installation_id cannot be empty")

        if not private_key or not private_key.strip():
            raise IrvinValidationError("private_key cannot be empty")

        if not app_id.isdigit():
            raise IrvinValidationError("app_id must be a numeric string")

        if not installation_id.isdigit():
            raise IrvinValidationError("installation_id must be a numeric string")

        result = self._tools.save_app_credentials(app_id, installation_id, private_key)
        return _safe_json_parse(result, context="save_app_credentials")

    def save_default_repo(self, owner: str, repo: str) -> dict[str, bool]:
        """Save default repository owner and name for GitHub operations.

        Stores the repository owner and name in the OS Keychain so that
        subsequent GitHub API calls can use them as defaults when no
        explicit repository is specified.

        Returns a dictionary with a success key indicating whether the
        operation completed successfully. Raises IrvinValidationError if
        owner or repo is empty.
        """
        if not owner or not owner.strip():
            raise IrvinValidationError("owner cannot be empty")

        if not repo or not repo.strip():
            raise IrvinValidationError("repo cannot be empty")

        result = self._tools.save_default_repo(owner, repo)
        return _safe_json_parse(result, context="save_default_repo")

    def is_authenticated(self) -> bool:
        """Check if GitHub App credentials exist in OS Keychain.

        Verifies that all three required credentials (App ID, Installation ID,
        and Private Key) are present in the OS Keychain. This does not
        validate that the credentials are correct or that the App is
        installed on any repository.

        Returns True if all credentials exist, False otherwise.
        """
        return bool(self._tools.is_authenticated())

    def delete_credentials(self) -> dict[str, bool]:
        """Delete all GitHub App credentials from OS Keychain.

        Removes the App ID, Installation ID, Private Key, and default
        repository entries from the OS Keychain. This effectively
        deauthenticates the SDK from GitHub.

        Returns a dictionary with a success key indicating whether the
        operation completed successfully.
        """
        result = self._tools.delete_credentials()
        return _safe_json_parse(result, context="delete_credentials")

    async def create_pr(
        self,
        title: str,
        body: str,
        head: str,
        base: str,
        draft: bool = False,
    ) -> PullRequest:
        """Create a pull request on GitHub.

        Creates a new pull request in the default repository using the
        authenticated GitHub App identity. The head branch must exist in
        the repository and contain commits not present in the base branch.

        When draft is True, the pull request is created in draft state and
        cannot be merged until marked as ready for review.

        Returns a PullRequest object containing the pull request details
        including number, title, html_url, state, head_branch, base_branch,
        and author. Use .to_dict() if you need the raw dictionary form.

        Raises IrvinValidationError if required parameters are empty.
        Propagates IrvinGitHubAuthError and IrvinGitHubAccessError from
        the Rust layer when authentication or repository access fails.
        """
        if not title or not title.strip():
            raise IrvinValidationError("title cannot be empty")

        if not head or not head.strip():
            raise IrvinValidationError("head branch cannot be empty")

        if not base or not base.strip():
            raise IrvinValidationError("base branch cannot be empty")

        result = await self._tools.create_pull_request(title, body, head, base, draft)
        data = _safe_json_parse(result, context="create_pull_request")
        return PullRequest.from_dict(data)

    async def list_prs(
        self,
        state: Optional[str] = None,
    ) -> list[PullRequest]:
        """List pull requests with optional state filter.

        Retrieves pull requests from the default repository. When state is
        provided, only pull requests matching that state are returned.
        Valid states are open, closed, and merged.

        When state is None, all pull requests are returned regardless of
        their current state.

        Returns a list of PullRequest objects, each containing pull request
        details including number, title, state, html_url, head_branch,
        base_branch, and author. Use .to_dict() on any result if you need
        the raw dictionary form.

        Raises ValueError if state is not a recognized value.
        """
        validated_state = PullRequestState.from_string(state)

        result = await self._tools.list_pull_requests(validated_state)
        data = _safe_json_parse(result, context="list_pull_requests")
        raw_list = data.get("pull_requests", [])
        return [PullRequest.from_dict(d) for d in raw_list]

    async def comment(self, number: int, body: str) -> PullRequestComment:
        """Post a comment to a pull request or issue.

        Creates a new comment on the specified pull request or issue number
        using the authenticated GitHub App identity. The body parameter
        supports GitHub Flavored Markdown formatting.

        Returns a PullRequestComment object containing the comment details
        including id, body, author, and created_at timestamp. Use .to_dict()
        if you need the raw dictionary form.

        Raises IrvinValidationError if number is not positive or body is empty.
        """
        if number < 1:
            raise IrvinValidationError("number must be a positive integer")

        if not body or not body.strip():
            raise IrvinValidationError("body cannot be empty")

        result = await self._tools.post_comment(number, body)
        data = _safe_json_parse(result, context="post_comment")
        return PullRequestComment.from_dict(data)

    async def get_check_suites(self, sha: str) -> list[dict[str, Any]]:
        """Retrieve check suites for a specific commit SHA.

        Fetches the check suites associated with the given commit SHA from
        the default repository using the authenticated GitHub App identity.

        Returns a list of dictionaries, each containing check suite details
        including id, status, conclusion, and head_sha.

        Raises IrvinValidationError if sha is empty.
        """
        if not sha or not sha.strip():
            raise IrvinValidationError("sha cannot be empty")

        result = await self._tools.get_check_suites(sha)
        parsed = safe_json_parse(result, context="get_check_suites")

        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return parsed.get("raw", [])
        return []
