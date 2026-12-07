"""Production tests for irvin.github module."""
import json

import pytest
from unittest.mock import AsyncMock, Mock

from irvin.github import (
    GitHubAPI,
    PullRequest,
    PullRequestComment,
    PullRequestState,
)
from irvin._json import safe_json_dict, safe_json_parse
from irvin.exceptions import IrvinInternalError, IrvinValidationError


class TestSafeJsonHelpers:
    """Tests for JSON parsing helpers used in the github module."""

    def test_safe_json_dict_parses_valid_json_string(self):
        raw = '{"success": true, "number": 42}'
        result = safe_json_dict(raw)
        assert result == {"success": True, "number": 42}

    def test_safe_json_dict_returns_dict_unchanged(self):
        original = {"success": True}
        result = safe_json_dict(original)
        assert result is original

    def test_safe_json_dict_invalid_json_raises_error(self):
        raw = "not valid json {"
        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict(raw, context="github response")
        assert "Failed to parse github response" in str(exc_info.value)

    def test_safe_json_dict_empty_string_raises_error(self):
        with pytest.raises(IrvinInternalError):
            safe_json_dict("")

    def test_safe_json_dict_long_json_truncated_in_error(self):
        long_json = "x" * 500
        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict(long_json)
        error_msg = str(exc_info.value)
        assert len(error_msg) < 400

    def test_safe_json_parse_parses_valid_json_array(self):
        raw = '[{"id": 1}, {"id": 2}]'
        result = safe_json_parse(raw)
        assert isinstance(result, list)
        assert len(result) == 2

    def test_safe_json_parse_returns_list_unchanged(self):
        original = [{"id": 1}]
        result = safe_json_parse(original)
        assert result is original

    def test_safe_json_parse_invalid_json_raises_error(self):
        with pytest.raises(IrvinInternalError):
            safe_json_parse("broken {", context="check suites")


class TestPullRequestState:
    """Tests for PullRequestState enum."""

    def test_from_string_valid(self):
        assert PullRequestState.from_string("open") == "open"
        assert PullRequestState.from_string("CLOSED") == "closed"
        assert PullRequestState.from_string("  merged  ") == "merged"

    def test_from_string_none(self):
        assert PullRequestState.from_string(None) is None

    def test_from_string_invalid(self):
        with pytest.raises(ValueError, match="Invalid pull request state"):
            PullRequestState.from_string("invalid")

    def test_from_string_empty(self):
        with pytest.raises(ValueError):
            PullRequestState.from_string("")


class TestPullRequest:
    """Tests for PullRequest dataclass."""

    def test_from_dict_complete(self):
        data = {
            "number": 42, "title": "Add feature X", "body": "This PR adds feature X",
            "state": "open", "html_url": "https://github.com/owner/repo/pull/42",
            "created_at": "2024-01-15T10:30:00Z", "updated_at": "2024-01-15T11:00:00Z",
            "head_branch": "feature-x", "base_branch": "main", "author": "developer",
        }
        pr = PullRequest.from_dict(data)
        assert pr.number == 42
        assert pr.title == "Add feature X"
        assert pr.body == "This PR adds feature X"
        assert pr.state == "open"
        assert pr.html_url == "https://github.com/owner/repo/pull/42"
        assert pr.head_branch == "feature-x"
        assert pr.base_branch == "main"
        assert pr.author == "developer"

    def test_from_dict_minimal(self):
        data = {"number": 1}
        pr = PullRequest.from_dict(data)
        assert pr.number == 1
        assert pr.title == ""
        assert pr.body is None
        assert pr.state == "unknown"

    def test_to_dict(self):
        pr = PullRequest(
            number=42, title="Test PR", body="Description", state="open",
            html_url="https://github.com/test", created_at="2024-01-15",
            updated_at="2024-01-15", head_branch="feature", base_branch="main", author="dev",
        )
        data = pr.to_dict()
        assert data["number"] == 42
        assert data["title"] == "Test PR"
        assert data["state"] == "open"

    def test_is_open(self):
        pr_open = PullRequest(number=1, title="", body=None, state="open",
                              html_url="", created_at="", updated_at="",
                              head_branch="", base_branch="", author="")
        pr_closed = PullRequest(number=2, title="", body=None, state="closed",
                                html_url="", created_at="", updated_at="",
                                head_branch="", base_branch="", author="")
        assert pr_open.is_open is True
        assert pr_closed.is_open is False

    def test_is_merged(self):
        pr_merged = PullRequest(number=1, title="", body=None, state="merged",
                                html_url="", created_at="", updated_at="",
                                head_branch="", base_branch="", author="")
        pr_open = PullRequest(number=2, title="", body=None, state="open",
                              html_url="", created_at="", updated_at="",
                              head_branch="", base_branch="", author="")
        assert pr_merged.is_merged is True
        assert pr_open.is_merged is False

    def test_round_trip_conversion(self):
        original = PullRequest(
            number=42, title="Round trip test", body="Body content", state="open",
            html_url="https://github.com/test/42", created_at="2024-01-15T10:00:00Z",
            updated_at="2024-01-15T11:00:00Z", head_branch="feature", base_branch="main",
            author="developer",
        )
        data = original.to_dict()
        restored = PullRequest.from_dict(data)
        assert restored.number == original.number
        assert restored.title == original.title
        assert restored.body == original.body
        assert restored.state == original.state


class TestPullRequestComment:
    """Tests for PullRequestComment dataclass."""

    def test_from_dict(self):
        data = {"id": 12345, "body": "LGTM!", "author": "reviewer", "created_at": "2024-01-15T12:00:00Z"}
        comment = PullRequestComment.from_dict(data)
        assert comment.id == 12345
        assert comment.body == "LGTM!"
        assert comment.author == "reviewer"
        assert comment.created_at == "2024-01-15T12:00:00Z"

    def test_from_dict_minimal(self):
        data = {}
        comment = PullRequestComment.from_dict(data)
        assert comment.id == 0
        assert comment.body == ""
        assert comment.author == ""

    def test_to_dict(self):
        comment = PullRequestComment(id=100, body="Test comment", author="dev", created_at="2024-01-15")
        data = comment.to_dict()
        assert data["id"] == 100
        assert data["body"] == "Test comment"
        assert data["author"] == "dev"


class TestGitHubAPI:
    """Tests for GitHubAPI class."""

    @pytest.fixture
    def mock_tools(self):
        tools = Mock()
        # Synchronous methods
        tools.save_app_credentials = Mock()
        tools.save_default_repo = Mock()
        tools.is_authenticated = Mock()
        tools.delete_credentials = Mock()
        # Asynchronous methods
        tools.create_pull_request = AsyncMock()
        tools.list_pull_requests = AsyncMock()
        tools.post_comment = AsyncMock()
        tools.get_check_suites = AsyncMock()
        return tools

    def test_init_stores_tools_reference(self, mock_tools):
        api = GitHubAPI(mock_tools)
        assert api._tools is mock_tools

    def test_save_app_credentials_success(self, mock_tools):
        mock_tools.save_app_credentials.return_value = json.dumps({"success": True})
        api = GitHubAPI(mock_tools)
        result = api.save_app_credentials("123", "456", "-----BEGIN RSA PRIVATE KEY-----")
        assert result == {"success": True}
        mock_tools.save_app_credentials.assert_called_once_with(
            "123", "456", "-----BEGIN RSA PRIVATE KEY-----"
        )

    def test_save_app_credentials_empty_app_id(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="app_id cannot be empty"):
            api.save_app_credentials("", "456", "key")
        mock_tools.save_app_credentials.assert_not_called()

    def test_save_app_credentials_empty_installation_id(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="installation_id cannot be empty"):
            api.save_app_credentials("123", "", "key")
        mock_tools.save_app_credentials.assert_not_called()

    def test_save_app_credentials_empty_private_key(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="private_key cannot be empty"):
            api.save_app_credentials("123", "456", "")
        mock_tools.save_app_credentials.assert_not_called()

    def test_save_app_credentials_non_numeric_app_id(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="app_id must be a numeric string"):
            api.save_app_credentials("abc", "456", "key")
        mock_tools.save_app_credentials.assert_not_called()

    def test_save_app_credentials_non_numeric_installation_id(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="installation_id must be a numeric string"):
            api.save_app_credentials("123", "xyz", "key")
        mock_tools.save_app_credentials.assert_not_called()

    def test_save_default_repo_success(self, mock_tools):
        mock_tools.save_default_repo.return_value = json.dumps({"success": True})
        api = GitHubAPI(mock_tools)
        result = api.save_default_repo("owner", "repo")
        assert result == {"success": True}
        mock_tools.save_default_repo.assert_called_once_with("owner", "repo")

    def test_save_default_repo_empty_owner(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="owner cannot be empty"):
            api.save_default_repo("", "repo")
        mock_tools.save_default_repo.assert_not_called()

    def test_save_default_repo_empty_repo(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="repo cannot be empty"):
            api.save_default_repo("owner", "")
        mock_tools.save_default_repo.assert_not_called()

    # ── is_authenticated (sync, returns bool) ──────────────────────────

    def test_is_authenticated_true(self, mock_tools):
        mock_tools.is_authenticated.return_value = True
        api = GitHubAPI(mock_tools)
        result = api.is_authenticated()
        assert result is True
        mock_tools.is_authenticated.assert_called_once()

    def test_is_authenticated_false(self, mock_tools):
        mock_tools.is_authenticated.return_value = False
        api = GitHubAPI(mock_tools)
        result = api.is_authenticated()
        assert result is False

    def test_is_authenticated_falsy_value(self, mock_tools):
        mock_tools.is_authenticated.return_value = 0
        api = GitHubAPI(mock_tools)
        assert api.is_authenticated() is False

    def test_delete_credentials_success(self, mock_tools):
        mock_tools.delete_credentials.return_value = json.dumps({"success": True})
        api = GitHubAPI(mock_tools)
        result = api.delete_credentials()
        assert result == {"success": True}
        mock_tools.delete_credentials.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_pr_success(self, mock_tools):
        mock_tools.create_pull_request.return_value = json.dumps({
            "number": 42, "title": "Test PR", "state": "open",
            "html_url": "https://github.com/owner/repo/pull/42",
            "head_branch": "feature", "base_branch": "main", "author": "dev",
        })
        api = GitHubAPI(mock_tools)
        result = await api.create_pr(title="Test PR", body="Description", head="feature", base="main")
        assert isinstance(result, PullRequest)
        assert result.number == 42
        assert result.title == "Test PR"
        assert result.is_open
        mock_tools.create_pull_request.assert_called_once_with(
            "Test PR", "Description", "feature", "main", False
        )

    @pytest.mark.asyncio
    async def test_create_pr_draft(self, mock_tools):
        mock_tools.create_pull_request.return_value = json.dumps({
            "number": 43, "title": "Draft", "state": "open",
            "html_url": "", "head_branch": "wip", "base_branch": "main", "author": "dev",
        })
        api = GitHubAPI(mock_tools)
        result = await api.create_pr(title="Draft PR", body="WIP", head="wip", base="main", draft=True)
        assert isinstance(result, PullRequest)
        assert result.number == 43
        mock_tools.create_pull_request.assert_called_once_with("Draft PR", "WIP", "wip", "main", True)

    @pytest.mark.asyncio
    async def test_create_pr_empty_title(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="title cannot be empty"):
            await api.create_pr("", "body", "head", "base")
        mock_tools.create_pull_request.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_pr_empty_head(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="head branch cannot be empty"):
            await api.create_pr("title", "body", "", "base")
        mock_tools.create_pull_request.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_pr_empty_base(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="base branch cannot be empty"):
            await api.create_pr("title", "body", "head", "")
        mock_tools.create_pull_request.assert_not_called()

    # ── list_prs (async, returns list[PullRequest]) ────────────────────

    @pytest.mark.asyncio
    async def test_list_prs_no_filter(self, mock_tools):
        mock_tools.list_pull_requests.return_value = json.dumps({
            "pull_requests": [
                {"number": 1, "title": "PR 1", "state": "open", "html_url": "", "head_branch": "", "base_branch": "", "author": ""},
                {"number": 2, "title": "PR 2", "state": "closed", "html_url": "", "head_branch": "", "base_branch": "", "author": ""},
            ]
        })
        api = GitHubAPI(mock_tools)
        result = await api.list_prs()
        assert len(result) == 2
        assert all(isinstance(pr, PullRequest) for pr in result)
        assert result[0].number == 1
        assert result[1].number == 2
        mock_tools.list_pull_requests.assert_called_once_with(None)

    @pytest.mark.asyncio
    async def test_list_prs_with_state_filter(self, mock_tools):
        mock_tools.list_pull_requests.return_value = json.dumps({
            "pull_requests": [
                {"number": 1, "title": "PR 1", "state": "open", "html_url": "", "head_branch": "", "base_branch": "", "author": ""}
            ]
        })
        api = GitHubAPI(mock_tools)
        result = await api.list_prs(state="OPEN")
        assert len(result) == 1
        assert result[0].is_open
        mock_tools.list_pull_requests.assert_called_once_with("open")

    @pytest.mark.asyncio
    async def test_list_prs_invalid_state(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(ValueError, match="Invalid pull request state"):
            await api.list_prs(state="invalid")
        mock_tools.list_pull_requests.assert_not_called()

    @pytest.mark.asyncio
    async def test_list_prs_empty_response(self, mock_tools):
        mock_tools.list_pull_requests.return_value = json.dumps({})
        api = GitHubAPI(mock_tools)
        result = await api.list_prs()
        assert result == []

    @pytest.mark.asyncio
    async def test_list_prs_merged_filter(self, mock_tools):
        mock_tools.list_pull_requests.return_value = json.dumps({
            "pull_requests": [
                {"number": 3, "title": "PR 3", "state": "merged", "html_url": "", "head_branch": "", "base_branch": "", "author": ""}
            ]
        })
        api = GitHubAPI(mock_tools)
        result = await api.list_prs(state="merged")
        assert len(result) == 1
        assert result[0].is_merged

    # ── comment (async, returns PullRequestComment) ────────────────────

    @pytest.mark.asyncio
    async def test_comment_success(self, mock_tools):
        mock_tools.post_comment.return_value = json.dumps({
            "id": 999, "body": "Test comment", "author": "bot", "created_at": "2024-01-15",
        })
        api = GitHubAPI(mock_tools)
        result = await api.comment(number=42, body="Test comment")
        assert isinstance(result, PullRequestComment)
        assert result.id == 999
        assert result.body == "Test comment"
        mock_tools.post_comment.assert_called_once_with(42, "Test comment")

    @pytest.mark.asyncio
    async def test_comment_zero_number(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="number must be a positive integer"):
            await api.comment(number=0, body="comment")
        mock_tools.post_comment.assert_not_called()

    @pytest.mark.asyncio
    async def test_comment_negative_number(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="number must be a positive integer"):
            await api.comment(number=-1, body="comment")
        mock_tools.post_comment.assert_not_called()

    @pytest.mark.asyncio
    async def test_comment_empty_body(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="body cannot be empty"):
            await api.comment(number=42, body="")
        mock_tools.post_comment.assert_not_called()

    @pytest.mark.asyncio
    async def test_comment_whitespace_body(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="body cannot be empty"):
            await api.comment(number=42, body="   ")
        mock_tools.post_comment.assert_not_called()

    # ── get_check_suites (async, returns list[dict]) ───────────────────

    @pytest.mark.asyncio
    async def test_get_check_suites_success(self, mock_tools):
        mock_tools.get_check_suites.return_value = json.dumps([
            {"id": 1, "status": "completed", "conclusion": "success", "head_sha": "abc123"},
            {"id": 2, "status": "in_progress", "conclusion": None, "head_sha": "abc123"},
        ])
        api = GitHubAPI(mock_tools)
        result = await api.get_check_suites("abc123")
        assert len(result) == 2
        assert result[0]["id"] == 1
        assert result[0]["conclusion"] == "success"
        assert result[1]["status"] == "in_progress"
        mock_tools.get_check_suites.assert_called_once_with("abc123")

    @pytest.mark.asyncio
    async def test_get_check_suites_empty_list(self, mock_tools):
        mock_tools.get_check_suites.return_value = json.dumps([])
        api = GitHubAPI(mock_tools)
        result = await api.get_check_suites("def456")
        assert result == []

    @pytest.mark.asyncio
    async def test_get_check_suites_empty_sha(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="sha cannot be empty"):
            await api.get_check_suites("")
        mock_tools.get_check_suites.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_check_suites_whitespace_sha(self, mock_tools):
        api = GitHubAPI(mock_tools)
        with pytest.raises(IrvinValidationError, match="sha cannot be empty"):
            await api.get_check_suites("   ")
        mock_tools.get_check_suites.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_check_suites_handles_dict_response(self, mock_tools):
        """If the FFI wraps the list in a dict with a 'raw' key, it is extracted."""
        mock_tools.get_check_suites.return_value = json.dumps({
            "raw": [{"id": 10, "status": "completed", "conclusion": "failure", "head_sha": "xyz"}]
        })
        api = GitHubAPI(mock_tools)
        result = await api.get_check_suites("xyz")
        assert len(result) == 1
        assert result[0]["id"] == 10


class TestGitHubAPIIntegration:
    """Integration tests for GitHubAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_full_pr_workflow(self):
        """Test complete workflow: authenticate, create PR, post comment."""
        mock_tools = Mock()
        mock_tools.is_authenticated = Mock(return_value=True)
        mock_tools.create_pull_request = AsyncMock(
            return_value=json.dumps({
                "number": 42, "title": "Feature PR", "state": "open",
                "html_url": "https://github.com/owner/repo/pull/42",
                "head_branch": "feature-branch", "base_branch": "main", "author": "bot",
            })
        )
        mock_tools.post_comment = AsyncMock(
            return_value=json.dumps({
                "id": 100, "body": "Review comment", "author": "bot", "created_at": "2024-01-15",
            })
        )

        api = GitHubAPI(mock_tools)

        # Check authentication (sync)
        assert api.is_authenticated() is True

        # Create PR (async, returns PullRequest)
        pr = await api.create_pr(
            title="Feature PR", body="New feature implementation",
            head="feature-branch", base="main",
        )
        assert isinstance(pr, PullRequest)
        assert pr.number == 42
        assert pr.is_open
        assert pr.head_branch == "feature-branch"

        # Post comment (async, returns PullRequestComment)
        comment = await api.comment(number=pr.number, body="Review comment")
        assert isinstance(comment, PullRequestComment)
        assert comment.id == 100
        assert comment.body == "Review comment"

    @pytest.mark.asyncio
    async def test_list_and_filter_prs(self):
        """Test listing PRs with different state filters."""
        mock_tools = Mock()
        mock_tools.list_pull_requests = AsyncMock(
            side_effect=[
                json.dumps({"pull_requests": [
                    {"number": 1, "title": "Open 1", "state": "open", "html_url": "", "head_branch": "", "base_branch": "", "author": ""},
                    {"number": 2, "title": "Open 2", "state": "open", "html_url": "", "head_branch": "", "base_branch": "", "author": ""},
                ]}),
                json.dumps({"pull_requests": [
                    {"number": 3, "title": "Merged 1", "state": "merged", "html_url": "", "head_branch": "", "base_branch": "", "author": ""},
                ]}),
            ]
        )
        api = GitHubAPI(mock_tools)

        # List open PRs
        open_prs = await api.list_prs(state="open")
        assert len(open_prs) == 2
        assert all(isinstance(pr, PullRequest) for pr in open_prs)
        assert all(pr.is_open for pr in open_prs)

        # List merged PRs
        merged_prs = await api.list_prs(state="merged")
        assert len(merged_prs) == 1
        assert all(pr.is_merged for pr in merged_prs)

    @pytest.mark.asyncio
    async def test_check_suites_after_push(self):
        """Test retrieving check suites for a specific commit SHA."""
        mock_tools = Mock()
        mock_tools.get_check_suites = AsyncMock(
            return_value=json.dumps([
                {"id": 1, "status": "completed", "conclusion": "success", "head_sha": "abc123"},
                {"id": 2, "status": "completed", "conclusion": "failure", "head_sha": "abc123"},
            ])
        )

        api = GitHubAPI(mock_tools)
        suites = await api.get_check_suites("abc123")

        assert len(suites) == 2
        assert suites[0]["conclusion"] == "success"
        assert suites[1]["conclusion"] == "failure"
        mock_tools.get_check_suites.assert_called_once_with("abc123")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
