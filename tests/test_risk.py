"""Production tests for irvin.risk module."""
import json
import pytest
from unittest.mock import AsyncMock, Mock

from irvin.risk import RiskAPI
from irvin._json import safe_json_dict
from irvin.exceptions import IrvinInternalError, IrvinValidationError
from irvin.types import RiskAssessment, RiskTier


class TestSafeJsonDict:
    """Tests for safe_json_dict helper function."""

    def test_parse_valid_json_string(self):
        """Valid JSON string is parsed correctly."""
        raw = '{"score": 75, "tier": "high", "blast_radius": 10}'
        result = safe_json_dict(raw)

        assert result == {"score": 75, "tier": "high", "blast_radius": 10}

    def test_return_dict_unchanged(self):
        """Already-parsed dict is returned as-is."""
        original = {"score": 50, "tier": "medium"}
        result = safe_json_dict(original)

        assert result is original

    def test_invalid_json_raises_error(self):
        """Invalid JSON raises IrvinInternalError."""
        raw = "not valid json {"

        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict(raw, context="risk assessment")

        assert "Failed to parse risk assessment" in str(exc_info.value)
        assert "not valid json" in str(exc_info.value)

    def test_empty_string_raises_error(self):
        """Empty string raises IrvinInternalError."""
        with pytest.raises(IrvinInternalError):
            safe_json_dict("")

    def test_non_string_non_dict_wrapped(self):
        """Non-string, non-dict values are wrapped in raw key."""
        result = safe_json_dict(123)
        assert result == {"raw": 123}

    def test_long_json_truncated_in_error(self):
        """Long JSON is truncated in error message."""
        long_json = "x" * 500

        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict(long_json)

        error_msg = str(exc_info.value)
        assert len(error_msg) < 400


class TestRiskAPI:
    """Tests for RiskAPI class."""

    @pytest.fixture
    def mock_risk_tools(self):
        """Create mock RiskTools."""
        tools = Mock()
        tools.evaluate = AsyncMock()
        return tools

    def test_init_stores_tools_reference(self, mock_risk_tools):
        """RiskAPI stores reference to RiskTools."""
        api = RiskAPI(mock_risk_tools)

        assert api._risk is mock_risk_tools

    @pytest.mark.asyncio
    async def test_evaluate_basic(self, mock_risk_tools):
        """evaluate returns RiskAssessment with basic data."""
        mock_risk_tools.evaluate.return_value = json.dumps({
            "score": 45,
            "tier": "medium",
            "blast_radius": 5,
            "approval_required": False,
            "justification_required": False,
            "signals": [
                {"name": "blast_radius_medium", "score": 20, "description": "5 dependent nodes"},
                {"name": "symbol_impact", "score": 25, "description": "Modifying public function"},
            ],
            "guardian_violations": [],
        })

        api = RiskAPI(mock_risk_tools)
        result = await api.evaluate("src/main.rs")

        assert isinstance(result, RiskAssessment)
        assert result.score == 45
        assert result.tier == RiskTier.MEDIUM
        assert result.blast_radius == 5
        assert result.approval_required is False
        assert result.justification_required is False
        assert len(result.signals) == 2
        assert result.signals[0]["name"] == "blast_radius_medium"
        assert result.guardian_violations == []
        mock_risk_tools.evaluate.assert_called_once_with("src/main.rs", None)

    @pytest.mark.asyncio
    async def test_evaluate_with_modified_lines(self, mock_risk_tools):
        """evaluate passes modified_lines to tools."""
        mock_risk_tools.evaluate.return_value = json.dumps({
            "score": 85,
            "tier": "high",
            "blast_radius": 15,
            "approval_required": True,
            "justification_required": True,
            "signals": [],
            "guardian_violations": [],
        })

        api = RiskAPI(mock_risk_tools)
        result = await api.evaluate("src/lib.rs", modified_lines=[10, 20, 30])

        assert result.score == 85
        assert result.tier == RiskTier.HIGH
        assert result.approval_required is True
        assert result.justification_required is True
        mock_risk_tools.evaluate.assert_called_once_with("src/lib.rs", [10, 20, 30])

    @pytest.mark.asyncio
    async def test_evaluate_critical_tier(self, mock_risk_tools):
        """evaluate handles critical tier correctly."""
        mock_risk_tools.evaluate.return_value = json.dumps({
            "score": 95,
            "tier": "critical",
            "blast_radius": 50,
            "approval_required": True,
            "justification_required": True,
            "signals": [
                {"name": "protected_branch", "score": 40, "description": "Mutation on main branch"},
            ],
            "guardian_violations": ["no-unwrap: .unwrap() detected at line 42"],
        })

        api = RiskAPI(mock_risk_tools)
        result = await api.evaluate("src/auth.rs", modified_lines=[42])

        assert result.tier == RiskTier.CRITICAL
        assert result.blast_radius == 50
        assert result.approval_required is True
        assert len(result.guardian_violations) == 1
        assert "no-unwrap" in result.guardian_violations[0]

    @pytest.mark.asyncio
    async def test_evaluate_low_tier(self, mock_risk_tools):
        """evaluate handles low tier correctly."""
        mock_risk_tools.evaluate.return_value = json.dumps({
            "score": 15,
            "tier": "low",
            "blast_radius": 0,
            "approval_required": False,
            "justification_required": False,
            "signals": [],
            "guardian_violations": [],
        })

        api = RiskAPI(mock_risk_tools)
        result = await api.evaluate("tests/test_utils.rs")

        assert result.tier == RiskTier.LOW
        assert result.score == 15
        assert result.approval_required is False

    @pytest.mark.asyncio
    async def test_evaluate_empty_file_path_raises_error(self, mock_risk_tools):
        """evaluate raises error on empty file_path."""
        api = RiskAPI(mock_risk_tools)

        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.evaluate("")

        mock_risk_tools.evaluate.assert_not_called()

    @pytest.mark.asyncio
    async def test_evaluate_whitespace_file_path_raises_error(self, mock_risk_tools):
        """evaluate raises error on whitespace-only file_path."""
        api = RiskAPI(mock_risk_tools)

        with pytest.raises(IrvinValidationError, match="file_path cannot be empty"):
            await api.evaluate("   ")

        mock_risk_tools.evaluate.assert_not_called()

    @pytest.mark.asyncio
    async def test_evaluate_invalid_line_number_raises_error(self, mock_risk_tools):
        """evaluate raises error on invalid line number."""
        api = RiskAPI(mock_risk_tools)

        with pytest.raises(IrvinValidationError, match="Invalid line number"):
            await api.evaluate("src/main.rs", modified_lines=[10, 0, 20])

        mock_risk_tools.evaluate.assert_not_called()

    @pytest.mark.asyncio
    async def test_evaluate_negative_line_number_raises_error(self, mock_risk_tools):
        """evaluate raises error on negative line number."""
        api = RiskAPI(mock_risk_tools)

        with pytest.raises(IrvinValidationError, match="Invalid line number"):
            await api.evaluate("src/main.rs", modified_lines=[-5])

        mock_risk_tools.evaluate.assert_not_called()

    @pytest.mark.asyncio
    async def test_evaluate_non_integer_line_raises_error(self, mock_risk_tools):
        """evaluate raises error on non-integer line number."""
        api = RiskAPI(mock_risk_tools)

        with pytest.raises(IrvinValidationError, match="Invalid line number"):
            await api.evaluate("src/main.rs", modified_lines=[10, "20", 30])

        mock_risk_tools.evaluate.assert_not_called()

    @pytest.mark.asyncio
    async def test_evaluate_invalid_json_raises_error(self, mock_risk_tools):
        """evaluate raises error on invalid JSON response."""
        mock_risk_tools.evaluate.return_value = "invalid json {"

        api = RiskAPI(mock_risk_tools)

        with pytest.raises(IrvinInternalError, match="Failed to parse risk assessment"):
            await api.evaluate("src/main.rs")

    @pytest.mark.asyncio
    async def test_evaluate_invalid_tier_defaults_to_low(self, mock_risk_tools):
        """evaluate defaults to LOW tier when tier value is invalid."""
        mock_risk_tools.evaluate.return_value = json.dumps({
            "score": 50,
            "tier": "invalid_tier",
            "blast_radius": 5,
            "approval_required": False,
            "justification_required": False,
            "signals": [],
            "guardian_violations": [],
        })

        api = RiskAPI(mock_risk_tools)
        result = await api.evaluate("src/main.rs")

        assert result.tier == RiskTier.LOW

    @pytest.mark.asyncio
    async def test_evaluate_missing_fields_uses_defaults(self, mock_risk_tools):
        """evaluate uses safe defaults for missing fields."""
        mock_risk_tools.evaluate.return_value = json.dumps({
            "score": 30,
            "tier": "low",
        })

        api = RiskAPI(mock_risk_tools)
        result = await api.evaluate("src/main.rs")

        assert result.score == 30
        assert result.tier == RiskTier.LOW
        assert result.blast_radius == 0
        assert result.approval_required is False
        assert result.justification_required is False
        assert result.signals == []
        assert result.guardian_violations == []

    @pytest.mark.asyncio
    async def test_evaluate_handles_dict_response(self, mock_risk_tools):
        """evaluate handles dict response without parsing."""
        mock_risk_tools.evaluate.return_value = {
            "score": 60,
            "tier": "medium",
            "blast_radius": 8,
            "approval_required": False,
            "justification_required": False,
            "signals": [],
            "guardian_violations": [],
        }

        api = RiskAPI(mock_risk_tools)
        result = await api.evaluate("src/main.rs")

        assert result.score == 60
        assert result.tier == RiskTier.MEDIUM

    @pytest.mark.asyncio
    async def test_evaluate_signals_with_non_dict_entries(self, mock_risk_tools):
        """evaluate handles signals with non-dict entries."""
        mock_risk_tools.evaluate.return_value = json.dumps({
            "score": 50,
            "tier": "medium",
            "blast_radius": 5,
            "approval_required": False,
            "justification_required": False,
            "signals": [
                {"name": "signal1", "score": 20},
                "plain string signal",
                123,
            ],
            "guardian_violations": [],
        })

        api = RiskAPI(mock_risk_tools)
        result = await api.evaluate("src/main.rs")

        assert len(result.signals) == 3
        assert result.signals[0]["name"] == "signal1"
        assert result.signals[1] == {"description": "plain string signal"}
        assert result.signals[2] == {"description": "123"}


class TestRiskAPIIntegration:
    """Integration tests for RiskAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_full_risk_assessment_workflow(self):
        """Test complete workflow evaluating risk."""
        mock_tools = Mock()
        mock_tools.evaluate = AsyncMock(return_value=json.dumps({
            "score": 88,
            "tier": "high",
            "blast_radius": 25,
            "approval_required": True,
            "justification_required": True,
            "signals": [
                {
                    "name": "blast_radius_large",
                    "score": 35,
                    "description": "25 dependent nodes in graph",
                    "source": "code_graph",
                },
                {
                    "name": "symbol_impact_critical",
                    "score": 30,
                    "description": "Modifying critical public symbol",
                    "source": "lsp",
                },
                {
                    "name": "latent_debt",
                    "score": 20,
                    "description": "File has pre-existing LSP errors",
                    "source": "lsp",
                },
                {
                    "name": "protected_branch",
                    "score": 3,
                    "description": "Mutation on protected branch",
                    "source": "git_ops",
                },
            ],
            "guardian_violations": [
                "no-unwrap: .unwrap() detected at line 42",
                "max-function-lines: function exceeds 50 lines",
            ],
        }))

        api = RiskAPI(mock_tools)

        assessment = await api.evaluate("src/auth.rs", modified_lines=[42, 100, 150])

        assert assessment.score == 88
        assert assessment.tier == RiskTier.HIGH
        assert assessment.blast_radius == 25
        assert assessment.approval_required is True
        assert assessment.justification_required is True
        assert len(assessment.signals) == 4
        assert assessment.signals[0]["name"] == "blast_radius_large"
        assert len(assessment.guardian_violations) == 2
        assert "no-unwrap" in assessment.guardian_violations[0]

    @pytest.mark.asyncio
    async def test_low_risk_change_no_approval(self):
        """Test that low-risk changes don't require approval."""
        mock_tools = Mock()
        mock_tools.evaluate = AsyncMock(return_value=json.dumps({
            "score": 20,
            "tier": "low",
            "blast_radius": 2,
            "approval_required": False,
            "justification_required": False,
            "signals": [
                {
                    "name": "blast_radius_small",
                    "score": 15,
                    "description": "2 dependent nodes in graph",
                },
            ],
            "guardian_violations": [],
        }))

        api = RiskAPI(mock_tools)
        assessment = await api.evaluate("tests/test_utils.rs", modified_lines=[10])

        assert assessment.score == 20
        assert assessment.tier == RiskTier.LOW
        assert assessment.approval_required is False
        assert assessment.justification_required is False
        assert len(assessment.guardian_violations) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
