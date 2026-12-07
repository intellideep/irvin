"""Production tests for irvin.git module."""
import json

import pytest
from unittest.mock import AsyncMock, Mock

from irvin.git import (
    CommitInfo,
    GitAPI,
    GitStatus,
)
from irvin._json import safe_json_parse
from irvin.exceptions import IrvinInternalError, IrvinValidationError


class TestSafeJsonParse:
    """Tests for safe_json_parse helper function used in git module."""

    def test_parse_valid_json_string(self):
        """Valid JSON string is parsed correctly."""
        raw = '{"branch": "main", "is_clean": true}'
        result = safe_json_parse(raw)
        assert result == {"branch": "main", "is_clean": True}

    def test_return_dict_unchanged(self):
        """Already-parsed dict is returned as-is."""
        original = {"branch": "main"}
        result = safe_json_parse(original)
        assert result is original

    def test_invalid_json_raises_error(self):
        """Invalid JSON raises IrvinInternalError."""
        raw = "not valid json {"
        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_parse(raw, context="git status")
        assert "Failed to parse git status" in str(exc_info.value)
        assert "not valid json" in str(exc_info.value)

    def test_empty_string_raises_error(self):
        """Empty string raises IrvinInternalError."""
        with pytest.raises(IrvinInternalError):
            safe_json_parse("")

    def test_non_string_non_dict_returned_unchanged(self):
        """Non-string, non-dict primitives pass through safe_json_parse."""
        assert safe_json_parse(123) == 123
        assert safe_json_parse(None) is None

    def test_long_json_truncated_in_error(self):
        """Long JSON is truncated in error message."""
        long_json = "x" * 500
        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_parse(long_json)
        error_msg = str(exc_info.value)
        assert len(error_msg) < 400


class TestGitStatus:
    """Tests for GitStatus dataclass."""

    def test_default_values(self):
        """GitStatus has sensible defaults."""
        status = GitStatus()

        assert status.branch == "unknown"
        assert status.is_clean is True
        assert status.modified == []
        assert status.untracked == []
        assert status.staged == []

    def test_from_dict_basic(self):
        """GitStatus can be created from basic dictionary."""
        data = {
            "branch": "feature-x",
            "is_clean": False,
            "modified": ["file1.py", "file2.py"],
            "untracked": ["new_file.py"],
            "staged": ["staged_file.py"],
        }

        status = GitStatus.from_dict(data)

        assert status.branch == "feature-x"
        assert status.is_clean is False
        assert len(status.modified) == 2
        assert len(status.untracked) == 1
        assert len(status.staged) == 1

    def test_from_dict_missing_fields(self):
        """GitStatus handles missing optional fields."""
        data = {"branch": "main"}

        status = GitStatus.from_dict(data)

        assert status.branch == "main"
        assert status.is_clean is True
        assert status.modified == []

    def test_to_dict(self):
        """GitStatus can be converted to dictionary."""
        status = GitStatus(
            branch="develop",
            is_clean=False,
            modified=["file.py"],
            untracked=[],
            staged=["staged.py"],
        )

        data = status.to_dict()

        assert data["branch"] == "develop"
        assert data["is_clean"] is False
        assert data["modified"] == ["file.py"]
        assert data["staged"] == ["staged.py"]

    def test_to_dict_returns_independent_lists(self):
        """to_dict returns independent list copies."""
        original_modified = ["file1.py"]
        status = GitStatus(modified=original_modified)

        data = status.to_dict()
        data["modified"].append("file2.py")

        assert "file2.py" not in status.modified

    def test_has_changes_when_clean(self):
        """has_changes returns False when repository is clean."""
        status = GitStatus(is_clean=True)

        assert status.has_changes is False

    def test_has_changes_with_modified(self):
        """has_changes returns True when there are modified files."""
        status = GitStatus(modified=["file.py"])

        assert status.has_changes is True

    def test_has_changes_with_untracked(self):
        """has_changes returns True when there are untracked files."""
        status = GitStatus(untracked=["new_file.py"])

        assert status.has_changes is True

    def test_has_changes_with_staged(self):
        """has_changes returns True when there are staged files."""
        status = GitStatus(staged=["staged.py"])

        assert status.has_changes is True

    def test_total_changes_empty(self):
        """total_changes returns 0 when no changes."""
        status = GitStatus()

        assert status.total_changes == 0

    def test_total_changes_with_files(self):
        """total_changes counts all changed files."""
        status = GitStatus(
            modified=["file1.py", "file2.py"],
            untracked=["new.py"],
            staged=["staged.py"],
        )

        assert status.total_changes == 4

    def test_round_trip_conversion(self):
        """GitStatus survives dict conversion round-trip."""
        original = GitStatus(
            branch="feature",
            is_clean=False,
            modified=["a.py", "b.py"],
            untracked=["c.py"],
            staged=["d.py"],
        )

        data = original.to_dict()
        restored = GitStatus.from_dict(data)

        assert restored.branch == original.branch
        assert restored.is_clean == original.is_clean
        assert restored.modified == original.modified
        assert restored.untracked == original.untracked
        assert restored.staged == original.staged


class TestCommitInfo:
    """Tests for CommitInfo dataclass."""

    def test_from_dict(self):
        """CommitInfo can be created from dictionary."""
        data = {
            "hash": "abc123def456",
            "message": "Fix bug in authentication",
            "author": "developer",
            "date": "2024-01-15 10:30:00",
        }

        commit = CommitInfo.from_dict(data)

        assert commit.hash == "abc123def456"
        assert commit.message == "Fix bug in authentication"
        assert commit.author == "developer"
        assert commit.date == "2024-01-15 10:30:00"

    def test_from_dict_missing_fields(self):
        """CommitInfo handles missing optional fields."""
        data = {}

        commit = CommitInfo.from_dict(data)

        assert commit.hash == ""
        assert commit.message == ""
        assert commit.author == ""
        assert commit.date == ""

    def test_to_dict(self):
        """CommitInfo can be converted to dictionary."""
        commit = CommitInfo(
            hash="abc123",
            message="Test commit",
            author="dev",
            date="2024-01-15",
        )

        data = commit.to_dict()

        assert data["hash"] == "abc123"
        assert data["message"] == "Test commit"
        assert data["author"] == "dev"
        assert data["date"] == "2024-01-15"

    def test_short_hash_long_hash(self):
        """short_hash returns first 8 characters."""
        commit = CommitInfo(
            hash="abc123def456789",
            message="Test",
            author="dev",
            date="2024-01-15",
        )

        assert commit.short_hash == "abc123de"

    def test_short_hash_short_hash(self):
        """short_hash returns full hash when less than 8 characters."""
        commit = CommitInfo(
            hash="abc123",
            message="Test",
            author="dev",
            date="2024-01-15",
        )

        assert commit.short_hash == "abc123"

    def test_summary_single_line(self):
        """summary returns first line of message."""
        commit = CommitInfo(
            hash="abc123",
            message="Fix authentication bug",
            author="dev",
            date="2024-01-15",
        )

        assert commit.summary == "Fix authentication bug"

    def test_summary_multiline(self):
        """summary returns only first line of multiline message."""
        commit = CommitInfo(
            hash="abc123",
            message="Fix bug\n\nDetailed description here",
            author="dev",
            date="2024-01-15",
        )

        assert commit.summary == "Fix bug"

    def test_summary_with_whitespace(self):
        """summary strips leading and trailing whitespace."""
        commit = CommitInfo(
            hash="abc123",
            message="  Fix bug  \n\nDetails",
            author="dev",
            date="2024-01-15",
        )

        assert commit.summary == "Fix bug"

    def test_round_trip_conversion(self):
        """CommitInfo survives dict conversion round-trip."""
        original = CommitInfo(
            hash="abc123def456",
            message="Test commit",
            author="developer",
            date="2024-01-15 10:30:00",
        )

        data = original.to_dict()
        restored = CommitInfo.from_dict(data)

        assert restored.hash == original.hash
        assert restored.message == original.message
        assert restored.author == original.author
        assert restored.date == original.date


class TestGitAPI:
    """Tests for GitAPI class."""

    @pytest.fixture
    def mock_git_tools(self):
        """Create mock GitTools."""
        tools = Mock()
        tools.status = AsyncMock()
        tools.diff = AsyncMock()
        tools.commit = AsyncMock()
        tools.log = AsyncMock()
        tools.undo_soft = AsyncMock()
        tools.undo_hard = AsyncMock()
        tools.push = AsyncMock()
        tools.fetch = AsyncMock()
        return tools

    def test_init_stores_tools_reference(self, mock_git_tools):
        """GitAPI stores reference to GitTools."""
        api = GitAPI(mock_git_tools)

        assert api._git is mock_git_tools

    @pytest.mark.asyncio
    async def test_status_success(self, mock_git_tools):
        """status returns GitStatus object."""
        mock_git_tools.status.return_value = json.dumps({
            "branch": "main",
            "is_clean": True,
            "modified": [],
            "untracked": [],
            "staged": [],
        })

        api = GitAPI(mock_git_tools)
        status = await api.status()

        assert isinstance(status, GitStatus)
        assert status.branch == "main"
        assert status.is_clean is True
        mock_git_tools.status.assert_called_once()

    @pytest.mark.asyncio
    async def test_status_with_changes(self, mock_git_tools):
        """status returns GitStatus with file lists."""
        mock_git_tools.status.return_value = json.dumps({
            "branch": "feature",
            "is_clean": False,
            "modified": ["file1.py"],
            "untracked": ["new.py"],
            "staged": ["staged.py"],
        })

        api = GitAPI(mock_git_tools)
        status = await api.status()

        assert status.branch == "feature"
        assert status.is_clean is False
        assert status.modified == ["file1.py"]
        assert status.untracked == ["new.py"]
        assert status.staged == ["staged.py"]

    @pytest.mark.asyncio
    async def test_status_invalid_json(self, mock_git_tools):
        """status raises error on invalid JSON."""
        mock_git_tools.status.return_value = "invalid json {"

        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse git status"):
            await api.status()

    @pytest.mark.asyncio
    async def test_diff_all_files(self, mock_git_tools):
        """diff returns unified diff for all files."""
        expected_diff = "--- a/file.py\n+++ b/file.py\n@@ -1 +1 @@\n-old\n+new"
        mock_git_tools.diff.return_value = expected_diff

        api = GitAPI(mock_git_tools)
        result = await api.diff()

        assert result == expected_diff
        mock_git_tools.diff.assert_called_once_with(None, False)

    @pytest.mark.asyncio
    async def test_diff_specific_file(self, mock_git_tools):
        """diff returns diff for specific file."""
        expected_diff = "--- a/file.py\n+++ b/file.py\n@@ -1 +1 @@\n-old\n+new"
        mock_git_tools.diff.return_value = expected_diff

        api = GitAPI(mock_git_tools)
        result = await api.diff(file_path="src/file.py")

        assert result == expected_diff
        mock_git_tools.diff.assert_called_once_with("src/file.py", False)

    @pytest.mark.asyncio
    async def test_diff_staged(self, mock_git_tools):
        """diff returns staged changes when staged=True."""
        expected_diff = "--- a/file.py\n+++ b/file.py\n@@ -1 +1 @@\n-old\n+new"
        mock_git_tools.diff.return_value = expected_diff

        api = GitAPI(mock_git_tools)
        result = await api.diff(staged=True)

        assert result == expected_diff
        mock_git_tools.diff.assert_called_once_with(None, True)

    @pytest.mark.asyncio
    async def test_diff_empty_file_path(self, mock_git_tools):
        """diff raises error on empty file_path."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.diff(file_path="")

        mock_git_tools.diff.assert_not_called()

    @pytest.mark.asyncio
    async def test_diff_whitespace_file_path(self, mock_git_tools):
        """diff raises error on whitespace-only file_path."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.diff(file_path="   ")

        mock_git_tools.diff.assert_not_called()

    @pytest.mark.asyncio
    async def test_commit_success(self, mock_git_tools):
        """commit creates commit and returns hash."""
        mock_git_tools.commit.return_value = "abc123def456"

        api = GitAPI(mock_git_tools)
        result = await api.commit("Fix bug")

        assert result == "abc123def456"
        mock_git_tools.commit.assert_called_once_with("Fix bug")

    @pytest.mark.asyncio
    async def test_commit_empty_message(self, mock_git_tools):
        """commit raises error on empty message."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="commit message cannot be empty"):
            await api.commit("")

        mock_git_tools.commit.assert_not_called()

    @pytest.mark.asyncio
    async def test_commit_whitespace_message(self, mock_git_tools):
        """commit raises error on whitespace-only message."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="commit message cannot be empty"):
            await api.commit("   ")

        mock_git_tools.commit.assert_not_called()

    @pytest.mark.asyncio
    async def test_log_default(self, mock_git_tools):
        """log returns list of CommitInfo objects from JSON dict."""
        mock_git_tools.log.return_value = json.dumps({
            "commits": [
                {
                    "hash": "abc123",
                    "message": "First commit",
                    "author": "dev1",
                    "date": "2024-01-15",
                },
                {
                    "hash": "def456",
                    "message": "Second commit",
                    "author": "dev2",
                    "date": "2024-01-14",
                },
            ]
        })

        api = GitAPI(mock_git_tools)
        commits = await api.log()

        assert len(commits) == 2
        assert all(isinstance(c, CommitInfo) for c in commits)
        assert commits[0].hash == "abc123"
        assert commits[1].hash == "def456"
        mock_git_tools.log.assert_called_once_with(20)

    @pytest.mark.asyncio
    async def test_log_custom_limit(self, mock_git_tools):
        """log respects max_commits parameter."""
        mock_git_tools.log.return_value = json.dumps({"commits": []})

        api = GitAPI(mock_git_tools)
        await api.log(max_commits=50)

        mock_git_tools.log.assert_called_once_with(50)

    @pytest.mark.asyncio
    async def test_log_zero_commits(self, mock_git_tools):
        """log raises error on max_commits < 1."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="max_commits must be at least 1"):
            await api.log(max_commits=0)

        mock_git_tools.log.assert_not_called()

    @pytest.mark.asyncio
    async def test_log_negative_commits(self, mock_git_tools):
        """log raises error on negative max_commits."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="max_commits must be at least 1"):
            await api.log(max_commits=-5)

        mock_git_tools.log.assert_not_called()

    @pytest.mark.asyncio
    async def test_log_invalid_json(self, mock_git_tools):
        """log raises error on invalid JSON."""
        mock_git_tools.log.return_value = "invalid json {"

        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse git log"):
            await api.log()

    @pytest.mark.asyncio
    async def test_log_handles_direct_list_response(self, mock_git_tools):
        """log handles a direct list of dicts returned from the Rust FFI."""
        mock_git_tools.log.return_value = [
            {
                "hash": "abc123",
                "message": "Direct list commit",
                "author": "dev1",
                "date": "2024-01-15",
            }
        ]

        api = GitAPI(mock_git_tools)
        commits = await api.log()

        assert len(commits) == 1
        assert commits[0].hash == "abc123"
        assert commits[0].message == "Direct list commit"

    @pytest.mark.asyncio
    async def test_undo_soft_success(self, mock_git_tools):
        """undo_soft returns result dictionary."""
        mock_git_tools.undo_soft.return_value = json.dumps({
            "success": True,
            "action": "undo_soft",
            "branch": "main",
            "has_commits": True,
        })

        api = GitAPI(mock_git_tools)
        result = await api.undo_soft()

        assert result["success"] is True
        assert result["action"] == "undo_soft"
        mock_git_tools.undo_soft.assert_called_once()

    @pytest.mark.asyncio
    async def test_undo_soft_invalid_json(self, mock_git_tools):
        """undo_soft raises error on invalid JSON."""
        mock_git_tools.undo_soft.return_value = "invalid json {"

        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse git undo_soft"):
            await api.undo_soft()

    @pytest.mark.asyncio
    async def test_undo_hard_success(self, mock_git_tools):
        """undo_hard returns result dictionary."""
        mock_git_tools.undo_hard.return_value = json.dumps({
            "success": True,
            "action": "undo_hard",
            "branch": "main",
            "has_commits": True,
            "warning": "All unstaged changes discarded",
        })

        api = GitAPI(mock_git_tools)
        result = await api.undo_hard()

        assert result["success"] is True
        assert result["action"] == "undo_hard"
        assert "warning" in result
        mock_git_tools.undo_hard.assert_called_once()

    @pytest.mark.asyncio
    async def test_undo_hard_invalid_json(self, mock_git_tools):
        """undo_hard raises error on invalid JSON."""
        mock_git_tools.undo_hard.return_value = "invalid json {"

        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse git undo_hard"):
            await api.undo_hard()

    @pytest.mark.asyncio
    async def test_push_default_remote(self, mock_git_tools):
        """push uses origin as default remote."""
        mock_git_tools.status.return_value = json.dumps({
            "branch": "feature",
            "is_clean": True,
        })
        mock_git_tools.push.return_value = True

        api = GitAPI(mock_git_tools)
        result = await api.push()

        assert result is True
        mock_git_tools.push.assert_called_once_with("origin", "feature")

    @pytest.mark.asyncio
    async def test_push_custom_remote(self, mock_git_tools):
        """push uses custom remote name."""
        mock_git_tools.status.return_value = json.dumps({
            "branch": "main",
            "is_clean": True,
        })
        mock_git_tools.push.return_value = True

        api = GitAPI(mock_git_tools)
        result = await api.push(remote="upstream")

        assert result is True
        mock_git_tools.push.assert_called_once_with("upstream", "main")

    @pytest.mark.asyncio
    async def test_push_explicit_branch(self, mock_git_tools):
        """push uses explicit branch parameter."""
        mock_git_tools.push.return_value = True

        api = GitAPI(mock_git_tools)
        result = await api.push(branch="develop")

        assert result is True
        mock_git_tools.push.assert_called_once_with("origin", "develop")
        mock_git_tools.status.assert_not_called()

    @pytest.mark.asyncio
    async def test_push_empty_remote(self, mock_git_tools):
        """push raises error on empty remote."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="remote cannot be empty"):
            await api.push(remote="")

        mock_git_tools.push.assert_not_called()

    @pytest.mark.asyncio
    async def test_push_whitespace_remote(self, mock_git_tools):
        """push raises error on whitespace-only remote."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="remote cannot be empty"):
            await api.push(remote="   ")

        mock_git_tools.push.assert_not_called()

    @pytest.mark.asyncio
    async def test_push_unknown_branch(self, mock_git_tools):
        """push raises error when branch cannot be detected."""
        mock_git_tools.status.return_value = json.dumps({
            "branch": "unknown",
            "is_clean": True,
        })

        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="Could not detect current branch"):
            await api.push()

        mock_git_tools.push.assert_not_called()

    @pytest.mark.asyncio
    async def test_fetch_default_remote(self, mock_git_tools):
        """fetch uses origin as default remote."""
        mock_git_tools.fetch.return_value = True

        api = GitAPI(mock_git_tools)
        result = await api.fetch()

        assert result is True
        mock_git_tools.fetch.assert_called_once_with("origin")

    @pytest.mark.asyncio
    async def test_fetch_custom_remote(self, mock_git_tools):
        """fetch uses custom remote name."""
        mock_git_tools.fetch.return_value = True

        api = GitAPI(mock_git_tools)
        result = await api.fetch(remote="upstream")

        assert result is True
        mock_git_tools.fetch.assert_called_once_with("upstream")

    @pytest.mark.asyncio
    async def test_fetch_empty_remote(self, mock_git_tools):
        """fetch raises error on empty remote."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="remote cannot be empty"):
            await api.fetch(remote="")

        mock_git_tools.fetch.assert_not_called()

    @pytest.mark.asyncio
    async def test_fetch_whitespace_remote(self, mock_git_tools):
        """fetch raises error on whitespace-only remote."""
        api = GitAPI(mock_git_tools)

        with pytest.raises(IrvinValidationError, match="remote cannot be empty"):
            await api.fetch(remote="   ")

        mock_git_tools.fetch.assert_not_called()


class TestGitAPIIntegration:
    """Integration tests for GitAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_status_and_commit_workflow(self):
        """Test complete workflow: check status, commit, verify."""
        mock_tools = Mock()

        # First status check shows changes
        mock_tools.status = AsyncMock(side_effect=[
            json.dumps({
                "branch": "feature",
                "is_clean": False,
                "modified": ["file.py"],
                "untracked": [],
                "staged": [],
            }),
            # Second status check after commit
            json.dumps({
                "branch": "feature",
                "is_clean": True,
                "modified": [],
                "untracked": [],
                "staged": [],
            }),
        ])
        mock_tools.commit = AsyncMock(return_value="abc123def456")

        api = GitAPI(mock_tools)

        # Check initial status
        status1 = await api.status()
        assert status1.has_changes is True
        assert status1.total_changes == 1

        # Commit changes
        commit_hash = await api.commit("Fix bug")
        assert commit_hash == "abc123def456"

        # Verify clean status
        status2 = await api.status()
        assert status2.has_changes is False
        assert status2.is_clean is True

    @pytest.mark.asyncio
    async def test_log_and_diff_workflow(self):
        """Test workflow: view log, then diff specific commit."""
        mock_tools = Mock()

        mock_tools.log = AsyncMock(return_value=json.dumps({
            "commits": [
                {
                    "hash": "abc123def456",
                    "message": "Fix authentication bug",
                    "author": "developer",
                    "date": "2024-01-15 10:30:00",
                }
            ]
        }))

        mock_tools.diff = AsyncMock(return_value=(
            "--- a/auth.py\n"
            "+++ b/auth.py\n"
            "@@ -10 +10 @@\n"
            "-    return user.authenticate()\n"
            "+    return await user.authenticate()\n"
        ))

        api = GitAPI(mock_tools)

        # Get commit history
        commits = await api.log(max_commits=10)
        assert len(commits) == 1

        commit = commits[0]
        assert commit.short_hash == "abc123de"
        assert "authentication" in commit.summary

        # View diff
        diff = await api.diff(file_path="auth.py")
        assert "authenticate" in diff
        assert "-    return user.authenticate()" in diff
        assert "+    return await user.authenticate()" in diff

    @pytest.mark.asyncio
    async def test_push_workflow_with_status_check(self):
        """Test workflow: check status, then push."""
        mock_tools = Mock()

        mock_tools.status = AsyncMock(return_value=json.dumps({
            "branch": "feature-x",
            "is_clean": True,
            "modified": [],
            "untracked": [],
            "staged": [],
        }))
        mock_tools.push = AsyncMock(return_value=True)

        api = GitAPI(mock_tools)

        # Verify clean status
        status = await api.status()
        assert status.is_clean is True
        assert status.branch == "feature-x"

        # Push current branch
        result = await api.push()
        assert result is True
        mock_tools.push.assert_called_once_with("origin", "feature-x")
