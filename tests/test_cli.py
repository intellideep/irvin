"""Production tests for irvin.cli module."""
import json

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from typer.testing import CliRunner

from irvin.cli import app
from irvin._engine import find_workspace as _find_workspace

runner = CliRunner()


class TestHelperFunctions:
    """Tests for CLI helper functions."""

    def test_find_workspace_returns_current_when_no_config(self, tmp_path):
        """find_workspace returns current directory when no .irvin.json exists."""
        with patch("irvin._engine.os.getcwd", return_value=str(tmp_path)):
            result = _find_workspace()
            assert result == tmp_path.resolve()

    def test_find_workspace_finds_config_in_parent(self, tmp_path):
        """find_workspace walks up to find .irvin.json in parent directory."""
        config_path = tmp_path / ".irvin.json"
        config_path.write_text("{}")
        child = tmp_path / "src" / "deep"
        child.mkdir(parents=True)

        result = _find_workspace(str(child))
        assert result == tmp_path.resolve()

    def test_find_workspace_uses_start_parameter(self, tmp_path):
        """find_workspace uses the start parameter when provided."""
        config_path = tmp_path / ".irvin.json"
        config_path.write_text("{}")

        result = _find_workspace(str(tmp_path))
        assert result == tmp_path.resolve()


class TestVersionCommand:
    """Tests for the version command."""

    def test_version_prints_version_string(self):
        """version command prints the SDK version."""
        with patch("irvin.__version__", "1.2.3"):
            result = runner.invoke(app, ["version"])
            assert result.exit_code == 0
            assert "1.2.3" in result.output


class TestInitCommand:
    """Tests for the init command."""

    def test_init_creates_config_file(self, tmp_path):
        """init creates .irvin.json in the target directory."""
        result = runner.invoke(app, ["init", str(tmp_path), "--skip-models"])
        assert result.exit_code == 0
        config_path = tmp_path / ".irvin.json"
        assert config_path.exists()

        config = json.loads(config_path.read_text())
        assert config["version"] == 1
        assert config["original_path"] == str(tmp_path.resolve())
        assert "workspace_hash" in config

    def test_init_creates_irvin_directory(self, tmp_path):
        """init creates the .irvin directory structure."""
        result = runner.invoke(app, ["init", str(tmp_path), "--skip-models"])
        assert result.exit_code == 0
        assert (tmp_path / ".irvin").is_dir()
        assert (Path.home() / ".irvin" / "models").is_dir()

    def test_init_refuses_to_overwrite_without_force(self, tmp_path):
        """init refuses to overwrite existing config without --force."""
        config_path = tmp_path / ".irvin.json"
        config_path.write_text('{"version": 1}')

        result = runner.invoke(app, ["init", str(tmp_path), "--skip-models"])
        assert result.exit_code == 1

    def test_init_overwrites_with_force_flag(self, tmp_path):
        """init overwrites existing config when --force is passed."""
        config_path = tmp_path / ".irvin.json"
        config_path.write_text('{"version": 1}')

        result = runner.invoke(
            app, ["init", str(tmp_path), "--skip-models", "--force"]
        )
        assert result.exit_code == 0

    def test_init_fails_for_nonexistent_path(self):
        """init fails when the target path does not exist."""
        result = runner.invoke(
            app, ["init", "/nonexistent/path/xyz", "--skip-models"]
        )
        assert result.exit_code == 1

    def test_init_detects_git_repository(self, tmp_path):
        """init sets git_enabled when .git directory exists."""
        (tmp_path / ".git").mkdir()

        result = runner.invoke(app, ["init", str(tmp_path), "--skip-models"])
        assert result.exit_code == 0

        config = json.loads((tmp_path / ".irvin.json").read_text())
        assert config["git_enabled"] is True

    def test_init_sets_git_disabled_without_repo(self, tmp_path):
        """init sets git_enabled to false when git init fails."""
        with patch(
            "subprocess.run", side_effect=FileNotFoundError("git not found")
        ):
            result = runner.invoke(app, ["init", str(tmp_path), "--skip-models"])
            assert result.exit_code == 0
            config = json.loads((tmp_path / ".irvin.json").read_text())
            assert config["git_enabled"] is False

    def test_init_uses_cwd_when_no_path_given(self, tmp_path, monkeypatch):
        """init uses current working directory when no path argument is given."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["init", "--skip-models"])
        assert result.exit_code == 0
        assert (tmp_path / ".irvin.json").exists()


class TestDoctorCommand:
    """Tests for the doctor command."""

    def test_doctor_reports_missing_config(self, tmp_path):
        """doctor reports workspace config as missing when no .irvin.json."""
        with patch("irvin.cli.find_workspace", return_value=tmp_path):
            result = runner.invoke(app, ["doctor"])
            assert result.exit_code == 0
            assert "Workspace config" in result.output

    def test_doctor_reports_rust_extension_status(self):
        """doctor includes Rust extension check in output."""
        with patch("irvin.cli.find_workspace", return_value=Path("/tmp")):
            result = runner.invoke(app, ["doctor"])
            assert result.exit_code == 0
            assert "Rust extension" in result.output


class TestHealthCommand:
    """Tests for the health command."""

    def test_health_calls_engine_and_shuts_down(self):
        """health creates an engine, queries health, and shuts down."""
        mock_engine = AsyncMock()
        mock_engine.health = AsyncMock(
            return_value={
                "status": "running",
                "is_operational": True,
                "lsp_available": True,
            }
        )
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["health"])
            assert result.exit_code == 0
            mock_engine.health.assert_awaited_once()
            mock_engine.shutdown.assert_awaited_once()


class TestSearchCommand:
    """Tests for the search command."""

    def test_search_displays_results_table(self):
        """search displays results in a formatted table."""
        mock_chunk = Mock()
        mock_chunk.file_path = "src/main.rs"
        mock_chunk.start_line = 10
        mock_chunk.end_line = 20
        mock_chunk.symbol = "main"

        mock_result = Mock()
        mock_result.chunk = mock_chunk
        mock_result.score = 0.95
        mock_result.formatted_context = "fn main() { }"

        mock_search = AsyncMock(return_value=[mock_result])
        mock_engine = AsyncMock()
        mock_engine.search = Mock()
        mock_engine.search.hybrid_search = mock_search
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["search", "main function"])
            assert result.exit_code == 0
            assert "src/main.rs" in result.output

    def test_search_handles_empty_results(self):
        """search displays a message when no results are found."""
        mock_search = AsyncMock(return_value=[])
        mock_engine = AsyncMock()
        mock_engine.search = Mock()
        mock_engine.search.hybrid_search = mock_search
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["search", "nonexistent"])
            assert result.exit_code == 0
            assert "No results" in result.output


class TestGitCommands:
    """Tests for Git-related commands."""

    def test_git_status_clean_repo(self):
        """git-status shows clean message for a clean repository."""
        mock_status = Mock()
        mock_status.is_clean = True
        mock_status.branch = "main"
        mock_status.modified = []
        mock_status.untracked = []
        mock_status.staged = []

        mock_git = AsyncMock()
        mock_git.status = AsyncMock(return_value=mock_status)

        mock_engine = AsyncMock()
        mock_engine.git = mock_git
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["git-status"])
            assert result.exit_code == 0
            assert "clean" in result.output.lower()

    def test_git_status_shows_modified_files(self):
        """git-status lists modified files."""
        mock_status = Mock()
        mock_status.is_clean = False
        mock_status.branch = "feature-x"
        mock_status.modified = ["src/main.rs", "src/lib.rs"]
        mock_status.untracked = []
        mock_status.staged = []

        mock_git = AsyncMock()
        mock_git.status = AsyncMock(return_value=mock_status)

        mock_engine = AsyncMock()
        mock_engine.git = mock_git
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["git-status"])
            assert result.exit_code == 0
            assert "src/main.rs" in result.output
            assert "feature-x" in result.output

    def test_git_commit_calls_engine(self):
        """git-commit calls the engine commit method."""
        mock_git = AsyncMock()
        mock_git.commit = AsyncMock(return_value="abc123def456")

        mock_engine = AsyncMock()
        mock_engine.git = mock_git
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["git-commit", "test commit message"])
            assert result.exit_code == 0
            mock_git.commit.assert_awaited_once_with("test commit message")
            assert "abc123de" in result.output

    def test_git_undo_soft_mode(self):
        """git-undo in soft mode calls undo_soft."""
        mock_git = AsyncMock()
        mock_git.undo_soft = AsyncMock(
            return_value={"success": True, "action": "undo_soft"}
        )

        mock_engine = AsyncMock()
        mock_engine.git = mock_git
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["git-undo", "soft"])
            assert result.exit_code == 0
            mock_git.undo_soft.assert_awaited_once()

    def test_git_undo_hard_requires_confirmation(self):
        """git-undo hard mode asks for confirmation."""
        mock_engine = AsyncMock()
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["git-undo", "hard"], input="n\n")
            assert "Aborted" in result.output

    def test_git_undo_invalid_mode(self):
        """git-undo rejects invalid mode arguments."""
        mock_engine = AsyncMock()
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["git-undo", "invalid"])
            assert result.exit_code == 0
            assert "Invalid mode" in result.output

    def test_git_diff_shows_output(self):
        """git-diff displays the diff text from the engine."""
        mock_git = AsyncMock()
        mock_git.diff = AsyncMock(
            return_value="--- a/file.rs\n+++ b/file.rs\n@@ -1 +1 @@\n-old\n+new"
        )

        mock_engine = AsyncMock()
        mock_engine.git = mock_git
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["git-diff"])
            assert result.exit_code == 0
            assert "old" in result.output
            assert "new" in result.output

    def test_git_diff_empty_shows_message(self):
        """git-diff shows a message when there are no changes."""
        mock_git = AsyncMock()
        mock_git.diff = AsyncMock(return_value="")

        mock_engine = AsyncMock()
        mock_engine.git = mock_git
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["git-diff"])
            assert result.exit_code == 0
            assert "No changes" in result.output

    def test_git_log_displays_commits(self):
        """git-log displays commit history in a table."""
        mock_commit = Mock()
        mock_commit.hash = "abc123"
        mock_commit.date = "2024-01-15"
        mock_commit.author = "dev"
        mock_commit.message = "Fix bug in auth module"

        mock_git = AsyncMock()
        mock_git.log = AsyncMock(return_value=[mock_commit])

        mock_engine = AsyncMock()
        mock_engine.git = mock_git
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["git-log"])
            assert result.exit_code == 0
            assert "abc123" in result.output
            assert "Fix bug" in result.output


class TestLicenseCommands:
    """Tests for license management commands."""

    def test_license_status_displays_tier(self):
        """license status shows the current license tier.
        LicenseTools.status() is synchronous and returns a dict."""
        mock_license = Mock()
        mock_license.status = Mock(
            return_value={
                "tier": "pro",
                "is_valid": True,
                "expires": "2025-12-31",
                "fingerprint": "abc123" * 10,
                "features": ["graph", "skills"],
            }
        )

        mock_engine = AsyncMock()
        mock_engine.license = mock_license
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["license", "status"])
            assert result.exit_code == 0
            assert "pro" in result.output
            mock_license.status.assert_called_once()

    def test_license_activate_calls_engine(self):
        """license activate passes the key to the engine.
        LicenseTools.activate() is async."""
        mock_license = AsyncMock()
        mock_license.activate = AsyncMock(
            return_value={"success": True, "tier": "pro"}
        )

        mock_engine = AsyncMock()
        mock_engine.license = mock_license
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["license", "activate", "test-key-123"])
            assert result.exit_code == 0
            mock_license.activate.assert_awaited_once_with("test-key-123")

    def test_license_deactivate_requires_confirmation(self):
        """license deactivate asks for confirmation before proceeding."""
        mock_engine = AsyncMock()
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["license", "deactivate"], input="n\n")
            assert result.exit_code == 0

    def test_license_deactivate_calls_engine(self):
        """license deactivate calls deactivate on the engine.
        LicenseTools.deactivate() is synchronous."""
        mock_license = Mock()
        mock_license.deactivate = Mock(return_value=True)

        mock_engine = AsyncMock()
        mock_engine.license = mock_license
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["license", "deactivate"], input="y\n")
            assert result.exit_code == 0
            mock_license.deactivate.assert_called_once()

    def test_license_purchase_shows_fingerprint(self):
        """license purchase displays the machine fingerprint.
        LicenseTools.status() is synchronous."""
        mock_license = Mock()
        mock_license.status = Mock(
            return_value={
                "fingerprint": "deadbeef12345678",
            }
        )

        mock_engine = AsyncMock()
        mock_engine.license = mock_license
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["license", "purchase"])
            assert result.exit_code == 0
            assert "deadbeef" in result.output


class TestStatsCommands:
    """Tests for statistics commands."""

    def test_stats_show_displays_summary(self):
        """stats show displays aggregated usage statistics.
        StatsTools.get_summary() is async."""
        mock_stats = AsyncMock()
        mock_stats.get_summary = AsyncMock(
            return_value={
                "total_llm_calls": 100,
                "successful_llm_calls": 95,
                "total_input_tokens": 50000,
                "total_output_tokens": 25000,
                "total_tokens_saved": 10000,
                "avg_compression_ratio": 0.65,
                "total_tasks": 50,
                "successful_tasks": 48,
                "total_cost_usd": 1.25,
                "avg_latency_ms": 450.0,
                "total_cache_hit_tokens": 5000,
                "total_web_searches": 10,
            }
        )

        mock_engine = AsyncMock()
        mock_engine.stats = mock_stats
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["stats", "show"])
            assert result.exit_code == 0
            assert "100" in result.output

    def test_stats_reset_requires_confirmation(self):
        """stats reset asks for confirmation before proceeding."""
        mock_engine = AsyncMock()
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["stats", "reset"], input="n\n")
            assert result.exit_code == 0

    def test_stats_reset_calls_engine(self):
        """stats reset calls the engine reset method.
        StatsTools.reset() is async."""
        mock_stats = AsyncMock()
        mock_stats.reset = AsyncMock()

        mock_engine = AsyncMock()
        mock_engine.stats = mock_stats
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["stats", "reset"], input="y\n")
            assert result.exit_code == 0
            mock_stats.reset.assert_awaited_once()


class TestGuardianCommands:
    """Tests for Guardian rule management commands."""

    def test_guardian_init_creates_rules_file(self, tmp_path):
        """guardian init creates guardian_rules.yaml with default template."""
        with patch("irvin.cli.find_workspace", return_value=tmp_path):
            result = runner.invoke(app, ["guardian", "init"])
            assert result.exit_code == 0
            rules_path = tmp_path / ".irvin" / "guardian_rules.yaml"
            assert rules_path.exists()
            content = rules_path.read_text()
            assert "no-unwrap" in content

    def test_guardian_init_skips_existing_file(self, tmp_path):
        """guardian init does not overwrite an existing rules file."""
        rules_dir = tmp_path / ".irvin"
        rules_dir.mkdir()
        rules_path = rules_dir / "guardian_rules.yaml"
        rules_path.write_text("existing content")

        with patch("irvin.cli.find_workspace", return_value=tmp_path):
            result = runner.invoke(app, ["guardian", "init"])
            assert result.exit_code == 0
            assert rules_path.read_text() == "existing content"

    def test_guardian_list_displays_rules(self):
        """guardian list shows active rules in a table.
        The CLI calls engine.list_guardian_rules() directly (not via guardian sub-API)."""
        mock_engine = AsyncMock()
        mock_engine.list_guardian_rules = AsyncMock(
            return_value=json.dumps({
                "rules": [
                    {
                        "id": "no-unwrap",
                        "severity": "error",
                        "source": "yaml",
                        "description": "Block unwrap",
                    },
                    {
                        "id": "max-lines",
                        "severity": "warning",
                        "source": "yaml",
                        "description": "Line limit",
                    },
                ]
            })
        )
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["guardian", "list"])
            assert result.exit_code == 0
            assert "no-unwrap" in result.output
            assert "max-lines" in result.output
            mock_engine.list_guardian_rules.assert_awaited_once()

    def test_guardian_add_calls_engine(self):
        """guardian add passes the rule to the engine.
        The CLI calls engine.add_guardian_rule() directly."""
        mock_engine = AsyncMock()
        mock_engine.add_guardian_rule = AsyncMock(
            return_value=json.dumps({"success": True, "total_rules": 5})
        )
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(
                app,
                [
                    "guardian",
                    "add",
                    "my-rule",
                    "My rule description",
                    r"\bunsafe\b",
                    "--severity",
                    "error",
                ],
            )
            assert result.exit_code == 0
            mock_engine.add_guardian_rule.assert_awaited_once()

    def test_guardian_validate_missing_file(self, tmp_path):
        """guardian validate reports error when rules file is missing."""
        with patch("irvin.cli.find_workspace", return_value=tmp_path):
            result = runner.invoke(app, ["guardian", "validate"])
            assert result.exit_code == 1

    def test_guardian_validate_valid_yaml(self, tmp_path):
        """guardian validate passes for valid YAML with correct structure."""
        rules_dir = tmp_path / ".irvin"
        rules_dir.mkdir()
        rules_path = rules_dir / "guardian_rules.yaml"
        rules_path.write_text(
            "version: 1\n"
            "rules:\n"
            "  - id: test-rule\n"
            "    description: Test\n"
            "    severity: warning\n"
            "    pattern:\n"
            "      type: regex\n"
            "      pattern: 'test'\n"
        )

        with patch("irvin.cli.find_workspace", return_value=tmp_path):
            result = runner.invoke(app, ["guardian", "validate"])
            assert result.exit_code == 0
            assert "valid" in result.output.lower()


class TestGitHubCommands:
    """Tests for GitHub integration commands."""

    def test_github_status_authenticated(self):
        """github status shows authenticated state.
        GitHubAPI.is_authenticated() is synchronous and returns bool."""
        mock_github_tools = Mock()
        mock_github_tools.is_authenticated = Mock(return_value=True)

        mock_engine = AsyncMock()
        mock_engine.github = mock_github_tools
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["github", "status"])
            assert result.exit_code == 0
            assert "authenticated" in result.output.lower()

    def test_github_status_not_authenticated(self):
        """github status shows not authenticated state.
        GitHubAPI.is_authenticated() is synchronous and returns bool."""
        mock_github_tools = Mock()
        mock_github_tools.is_authenticated = Mock(return_value=False)

        mock_engine = AsyncMock()
        mock_engine.github = mock_github_tools
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["github", "status"])
            assert result.exit_code == 0
            assert "not authenticated" in result.output.lower()

    def test_github_logout_requires_confirmation(self):
        """github logout asks for confirmation before removing credentials."""
        mock_engine = AsyncMock()
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["github", "logout"], input="n\n")
            assert result.exit_code == 0

    def test_github_logout_calls_engine(self):
        """github logout calls delete_credentials on the engine.
        GitHubAPI.delete_credentials() is synchronous."""
        mock_github_tools = Mock()
        mock_github_tools.delete_credentials = Mock(
            return_value=json.dumps({"success": True})
        )

        mock_engine = AsyncMock()
        mock_engine.github = mock_github_tools
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["github", "logout"], input="y\n")
            assert result.exit_code == 0
            mock_github_tools.delete_credentials.assert_called_once()


class TestHistoryCommand:
    """Tests for the history command."""

    def test_history_file_query(self):
        """history with a file path queries file history.
        HistorianTools.get_file_history() is async."""
        mock_historian = AsyncMock()
        mock_historian.get_file_history = AsyncMock(return_value=[])

        mock_engine = AsyncMock()
        mock_engine.historian = mock_historian
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["history", "src/main.rs"])
            assert result.exit_code == 0
            mock_historian.get_file_history.assert_awaited_once()

    def test_history_natural_language_query(self):
        """history with natural language calls query_narrative.
        HistorianTools.query_narrative() is async and returns JSON string."""
        mock_historian = AsyncMock()
        mock_historian.query_narrative = AsyncMock(
            return_value=json.dumps(
                {
                    "narrative": "## History\nNo entries found.",
                    "entries": [],
                }
            )
        )

        mock_engine = AsyncMock()
        mock_engine.historian = mock_historian
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["history", "why was auth added"])
            assert result.exit_code == 0
            mock_historian.query_narrative.assert_awaited_once()


class TestEngineCleanup:
    """Tests that verify engine shutdown is always called."""

    def test_health_shuts_down_on_exception(self):
        """health shuts down the engine even if health check fails."""
        mock_engine = AsyncMock()
        mock_engine.health = AsyncMock(side_effect=Exception("test error"))
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["health"])
            assert result.exception is not None
            assert "test error" in str(result.exception)
            mock_engine.shutdown.assert_awaited_once()

    def test_search_shuts_down_on_exception(self):
        """search shuts down the engine even if search fails."""
        mock_search = AsyncMock(side_effect=Exception("search error"))
        mock_engine = AsyncMock()
        mock_engine.search = Mock()
        mock_engine.search.hybrid_search = mock_search
        mock_engine.shutdown = AsyncMock()

        with patch("irvin._engine.create_engine", return_value=mock_engine):
            result = runner.invoke(app, ["search", "query"])
            assert result.exception is not None
            assert "search error" in str(result.exception)
            mock_engine.shutdown.assert_awaited_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
