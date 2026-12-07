"""Production tests for irvin.guardian module."""
import json

import pytest
from unittest.mock import AsyncMock, Mock

from irvin.guardian import (
    DEFAULT_RULES_TEMPLATE,
    Diagnostic,
    GuardianAPI,
    GuardianRule,
    ValidationResult,
)
from irvin._json import safe_json_dict
from irvin.exceptions import IrvinInternalError, IrvinValidationError


class TestSafeJsonDict:
    """Tests for the safe_json_dict helper used internally by GuardianAPI."""

    def test_parse_valid_json_string(self):
        """Valid JSON string is parsed correctly."""
        raw = '{"rules": [], "count": 0}'
        result = safe_json_dict(raw)

        assert result == {"rules": [], "count": 0}

    def test_return_dict_unchanged(self):
        """Already-parsed dict is returned as-is."""
        original = {"rules": []}
        result = safe_json_dict(original)

        assert result is original

    def test_invalid_json_raises_error(self):
        """Invalid JSON raises IrvinInternalError."""
        raw = "not valid json {"

        with pytest.raises(IrvinInternalError) as exc_info:
            safe_json_dict(raw, context="guardian rules")

        assert "Failed to parse guardian rules" in str(exc_info.value)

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


class TestDiagnostic:
    """Tests for Diagnostic dataclass."""

    def test_from_ffi_result(self):
        """Diagnostic can be created from FFI result object."""
        mock_diag = Mock()
        mock_diag.line = 42
        mock_diag.column = 10
        mock_diag.severity = "error"
        mock_diag.message = "undefined variable"
        mock_diag.source = "rustc"
        mock_diag.code = "E0425"

        diag = Diagnostic.from_ffi(mock_diag)

        assert diag.line == 42
        assert diag.column == 10
        assert diag.severity == "error"
        assert diag.message == "undefined variable"
        assert diag.source == "rustc"
        assert diag.code == "E0425"

    def test_from_ffi_with_none_optional_fields(self):
        """Diagnostic handles None values for optional fields."""
        mock_diag = Mock()
        mock_diag.line = 1
        mock_diag.column = 0
        mock_diag.severity = "warning"
        mock_diag.message = "unused variable"
        mock_diag.source = None
        mock_diag.code = None

        diag = Diagnostic.from_ffi(mock_diag)

        assert diag.source is None
        assert diag.code is None

    def test_to_dict(self):
        """Diagnostic converts to dictionary correctly."""
        diag = Diagnostic(
            line=10,
            column=5,
            severity="error",
            message="type mismatch",
            source="mypy",
            code="E1001",
        )

        result = diag.to_dict()

        assert result == {
            "line": 10,
            "column": 5,
            "severity": "error",
            "message": "type mismatch",
            "source": "mypy",
            "code": "E1001",
        }

    def test_to_dict_with_none_optionals(self):
        """Diagnostic to_dict includes None values for optional fields."""
        diag = Diagnostic(
            line=1,
            column=0,
            severity="warning",
            message="test",
        )

        result = diag.to_dict()

        assert result["source"] is None
        assert result["code"] is None


class TestValidationResult:
    """Tests for ValidationResult dataclass."""

    def test_from_ffi_result_safe(self):
        """ValidationResult from safe FFI result."""
        mock_result = Mock()
        mock_result.is_safe = True
        mock_result.new_errors = []
        mock_result.new_warnings = []
        mock_result.guardian_violations = []
        mock_result.suggested_fix = None

        vr = ValidationResult.from_ffi_result(mock_result)

        assert vr.is_safe is True
        assert vr.new_errors == []
        assert vr.new_warnings == []
        assert vr.guardian_violations == []
        assert vr.suggested_fix is None

    def test_from_ffi_result_with_errors(self):
        """ValidationResult from FFI result with errors and warnings."""
        mock_error = Mock()
        mock_error.line = 10
        mock_error.column = 5
        mock_error.severity = "error"
        mock_error.message = "compilation error"
        mock_error.source = "rustc"
        mock_error.code = "E0001"

        mock_warning = Mock()
        mock_warning.line = 20
        mock_warning.column = 0
        mock_warning.severity = "warning"
        mock_warning.message = "unused import"
        mock_warning.source = "rustc"
        mock_warning.code = "W0001"

        mock_result = Mock()
        mock_result.is_safe = False
        mock_result.new_errors = [mock_error]
        mock_result.new_warnings = [mock_warning]
        mock_result.guardian_violations = ["no-unwrap: violation at line 15"]
        mock_result.suggested_fix = "Replace .unwrap() with ? operator"

        vr = ValidationResult.from_ffi_result(mock_result)

        assert vr.is_safe is False
        assert len(vr.new_errors) == 1
        assert vr.new_errors[0].line == 10
        assert vr.new_errors[0].message == "compilation error"
        assert len(vr.new_warnings) == 1
        assert vr.new_warnings[0].message == "unused import"
        assert len(vr.guardian_violations) == 1
        assert vr.suggested_fix == "Replace .unwrap() with ? operator"

    def test_to_dict(self):
        """ValidationResult converts to dictionary correctly."""
        vr = ValidationResult(
            is_safe=False,
            new_errors=[
                Diagnostic(line=1, column=0, severity="error", message="err1"),
            ],
            new_warnings=[
                Diagnostic(line=2, column=0, severity="warning", message="warn1"),
                Diagnostic(line=3, column=0, severity="warning", message="warn2"),
            ],
            guardian_violations=["violation1", "violation2"],
            suggested_fix="fix suggestion",
        )

        result = vr.to_dict()

        assert result["is_safe"] is False
        assert len(result["new_errors"]) == 1
        assert result["new_errors"][0]["message"] == "err1"
        assert len(result["new_warnings"]) == 2
        assert len(result["guardian_violations"]) == 2
        assert result["suggested_fix"] == "fix suggestion"

    def test_error_count_property(self):
        """error_count returns correct count."""
        vr = ValidationResult(
            is_safe=False,
            new_errors=[
                Diagnostic(line=1, column=0, severity="error", message="e1"),
                Diagnostic(line=2, column=0, severity="error", message="e2"),
            ],
        )
        assert vr.error_count == 2

    def test_warning_count_property(self):
        """warning_count returns correct count."""
        vr = ValidationResult(
            is_safe=True,
            new_warnings=[
                Diagnostic(line=1, column=0, severity="warning", message="w1"),
            ],
        )
        assert vr.warning_count == 1

    def test_violation_count_property(self):
        """violation_count returns correct count."""
        vr = ValidationResult(
            is_safe=False,
            guardian_violations=["v1", "v2", "v3"],
        )
        assert vr.violation_count == 3

    def test_total_issues_property(self):
        """total_issues sums all issue types."""
        vr = ValidationResult(
            is_safe=False,
            new_errors=[
                Diagnostic(line=1, column=0, severity="error", message="e1"),
            ],
            new_warnings=[
                Diagnostic(line=2, column=0, severity="warning", message="w1"),
                Diagnostic(line=3, column=0, severity="warning", message="w2"),
            ],
            guardian_violations=["v1"],
        )
        assert vr.total_issues == 4

    def test_total_issues_empty(self):
        """total_issues returns 0 for clean result."""
        vr = ValidationResult(is_safe=True)
        assert vr.total_issues == 0


class TestGuardianRule:
    """Tests for GuardianRule dataclass."""

    def test_from_dict_complete(self):
        """GuardianRule from complete dictionary."""
        data = {
            "id": "no-unwrap",
            "description": "Blocks unwrap calls",
            "severity": "error",
            "pattern": {"type": "regex", "pattern": r"\.unwrap\(\)"},
            "file_glob": "*.rs",
            "suggested_fix": "Use ? operator",
            "enabled": True,
            "source": "yaml",
        }

        rule = GuardianRule.from_dict(data)

        assert rule.id == "no-unwrap"
        assert rule.description == "Blocks unwrap calls"
        assert rule.severity == "error"
        assert rule.pattern["type"] == "regex"
        assert rule.file_glob == "*.rs"
        assert rule.suggested_fix == "Use ? operator"
        assert rule.enabled is True
        assert rule.source == "yaml"

    def test_from_dict_minimal(self):
        """GuardianRule from minimal dictionary uses defaults."""
        data = {
            "id": "test-rule",
            "description": "Test",
            "severity": "warning",
        }

        rule = GuardianRule.from_dict(data)

        assert rule.id == "test-rule"
        assert rule.pattern == {}
        assert rule.file_glob is None
        assert rule.suggested_fix is None
        assert rule.enabled is True
        assert rule.source == "yaml"

    def test_to_dict(self):
        """GuardianRule converts to dictionary correctly."""
        rule = GuardianRule(
            id="test",
            description="Test rule",
            severity="error",
            pattern={"type": "regex", "pattern": "test"},
            file_glob="*.py",
            suggested_fix="Fix it",
        )

        result = rule.to_dict()

        assert result["id"] == "test"
        assert result["description"] == "Test rule"
        assert result["severity"] == "error"
        assert result["pattern"]["type"] == "regex"
        assert result["file_glob"] == "*.py"
        assert result["suggested_fix"] == "Fix it"
        assert result["enabled"] is True

    def test_to_dict_excludes_none_optionals(self):
        """to_dict excludes None optional fields."""
        rule = GuardianRule(
            id="test",
            description="Test",
            severity="warning",
        )

        result = rule.to_dict()

        assert "file_glob" not in result
        assert "suggested_fix" not in result

    def test_validate_valid_regex_rule(self):
        """validate passes for valid regex rule."""
        rule = GuardianRule(
            id="test",
            description="Test rule",
            severity="error",
            pattern={"type": "regex", "pattern": r"\.unwrap\(\)"},
        )
        rule.validate()

    def test_validate_valid_ast_rule(self):
        """validate passes for valid AST rule."""
        rule = GuardianRule(
            id="test",
            description="Test rule",
            severity="warning",
            pattern={"type": "ast", "query": "(function_item) @func"},
        )
        rule.validate()

    def test_validate_empty_id_raises_error(self):
        """validate raises error for empty id."""
        rule = GuardianRule(
            id="",
            description="Test",
            severity="error",
            pattern={"type": "regex", "pattern": "test"},
        )
        with pytest.raises(IrvinValidationError, match="Rule id cannot be empty"):
            rule.validate()

    def test_validate_whitespace_id_raises_error(self):
        """validate raises error for whitespace-only id."""
        rule = GuardianRule(
            id="   ",
            description="Test",
            severity="error",
            pattern={"type": "regex", "pattern": "test"},
        )
        with pytest.raises(IrvinValidationError, match="Rule id cannot be empty"):
            rule.validate()

    def test_validate_empty_description_raises_error(self):
        """validate raises error for empty description."""
        rule = GuardianRule(
            id="test",
            description="",
            severity="error",
            pattern={"type": "regex", "pattern": "test"},
        )
        with pytest.raises(IrvinValidationError, match="Rule description cannot be empty"):
            rule.validate()

    def test_validate_invalid_severity_raises_error(self):
        """validate raises error for invalid severity."""
        rule = GuardianRule(
            id="test",
            description="Test",
            severity="critical",
            pattern={"type": "regex", "pattern": "test"},
        )
        with pytest.raises(IrvinValidationError, match="Invalid severity"):
            rule.validate()

    def test_validate_empty_pattern_raises_error(self):
        """validate raises error for empty pattern."""
        rule = GuardianRule(
            id="test",
            description="Test",
            severity="error",
            pattern={},
        )
        with pytest.raises(IrvinValidationError, match="Rule pattern cannot be empty"):
            rule.validate()

    def test_validate_invalid_pattern_type_raises_error(self):
        """validate raises error for invalid pattern type."""
        rule = GuardianRule(
            id="test",
            description="Test",
            severity="error",
            pattern={"type": "invalid"},
        )
        with pytest.raises(IrvinValidationError, match="Invalid pattern type"):
            rule.validate()

    def test_validate_regex_without_pattern_field_raises_error(self):
        """validate raises error for regex without pattern field."""
        rule = GuardianRule(
            id="test",
            description="Test",
            severity="error",
            pattern={"type": "regex"},
        )
        with pytest.raises(IrvinValidationError, match="must include a 'pattern' field"):
            rule.validate()

    def test_validate_ast_without_query_field_raises_error(self):
        """validate raises error for AST without query field."""
        rule = GuardianRule(
            id="test",
            description="Test",
            severity="error",
            pattern={"type": "ast"},
        )
        with pytest.raises(IrvinValidationError, match="must include a 'query' field"):
            rule.validate()

    def test_round_trip_conversion(self):
        """GuardianRule survives dict round-trip."""
        original = GuardianRule(
            id="round-trip",
            description="Test round trip",
            severity="warning",
            pattern={"type": "regex", "pattern": "test.*pattern"},
            file_glob="*.rs,*.py",
            suggested_fix="Apply this fix",
            enabled=True,
        )

        data = original.to_dict()
        restored = GuardianRule.from_dict(data)

        assert restored.id == original.id
        assert restored.description == original.description
        assert restored.severity == original.severity
        assert restored.pattern == original.pattern
        assert restored.file_glob == original.file_glob
        assert restored.suggested_fix == original.suggested_fix


class TestDefaultRulesTemplate:
    """Tests for DEFAULT_RULES_TEMPLATE constant."""

    def test_template_is_valid_yaml(self):
        """DEFAULT_RULES_TEMPLATE is valid YAML."""
        import yaml
        data = yaml.safe_load(DEFAULT_RULES_TEMPLATE)
        assert "version" in data
        assert "rules" in data
        assert isinstance(data["rules"], list)

    def test_template_contains_required_rules(self):
        """Template contains all four default rules."""
        import yaml
        data = yaml.safe_load(DEFAULT_RULES_TEMPLATE)
        rule_ids = [r["id"] for r in data["rules"]]

        assert "no-unwrap" in rule_ids
        assert "no-println-prod" in rule_ids
        assert "max-function-lines" in rule_ids
        assert "no-hardcoded-secrets" in rule_ids

    def test_template_rules_have_required_fields(self):
        """Each rule in template has all required fields."""
        import yaml
        data = yaml.safe_load(DEFAULT_RULES_TEMPLATE)

        for rule in data["rules"]:
            assert "id" in rule
            assert "description" in rule
            assert "severity" in rule
            assert "pattern" in rule
            assert "type" in rule["pattern"]
            assert rule["severity"] in ("error", "warning", "info")


class TestGuardianAPI:
    """Tests for GuardianAPI class."""

    @pytest.fixture
    def mock_engine(self):
        """Create mock IrvinEnginePy."""
        engine = Mock()
        engine.validate_diff = AsyncMock()
        engine.validate_write = AsyncMock()
        engine.list_guardian_rules = AsyncMock()
        engine.add_guardian_rule = AsyncMock()
        engine.reload_guardian_rules = AsyncMock()
        return engine

    def test_init_stores_engine_reference(self, mock_engine):
        """GuardianAPI stores engine reference."""
        api = GuardianAPI(mock_engine)
        assert api._engine is mock_engine

    @pytest.mark.asyncio
    async def test_validate_diff_success(self, mock_engine):
        """validate_diff returns a ValidationResult instance."""
        mock_error = Mock()
        mock_error.line = 10
        mock_error.column = 5
        mock_error.severity = "error"
        mock_error.message = "type error"
        mock_error.source = "rustc"
        mock_error.code = "E001"

        mock_result = Mock()
        mock_result.is_safe = False
        mock_result.new_errors = [mock_error]
        mock_result.new_warnings = []
        mock_result.guardian_violations = []
        mock_result.suggested_fix = None

        mock_engine.validate_diff.return_value = mock_result
        api = GuardianAPI(mock_engine)

        result = await api.validate_diff("--- a/test.rs\n+++ b/test.rs\n@@ ...")

        assert isinstance(result, ValidationResult)
        assert result.is_safe is False
        assert len(result.new_errors) == 1
        assert result.new_errors[0].line == 10

    @pytest.mark.asyncio
    async def test_validate_diff_empty_raises_error(self, mock_engine):
        """validate_diff raises error on empty diff."""
        api = GuardianAPI(mock_engine)

        with pytest.raises(IrvinValidationError, match="diff cannot be empty"):
            await api.validate_diff("")

    @pytest.mark.asyncio
    async def test_validate_diff_whitespace_raises_error(self, mock_engine):
        """validate_diff raises error on whitespace-only diff."""
        api = GuardianAPI(mock_engine)

        with pytest.raises(IrvinValidationError, match="diff cannot be empty"):
            await api.validate_diff("   \n\n  ")

    @pytest.mark.asyncio
    async def test_validate_write_success(self, mock_engine):
        """validate_write returns a ValidationResult instance."""
        mock_result = Mock()
        mock_result.is_safe = True
        mock_result.new_errors = []
        mock_result.new_warnings = []
        mock_result.guardian_violations = []
        mock_result.suggested_fix = None

        mock_engine.validate_write.return_value = mock_result
        api = GuardianAPI(mock_engine)

        result = await api.validate_write("src/main.rs", "fn main() {}")

        assert isinstance(result, ValidationResult)
        assert result.is_safe is True

    @pytest.mark.asyncio
    async def test_validate_write_empty_file_raises_error(self, mock_engine):
        """validate_write raises error on empty file path."""
        api = GuardianAPI(mock_engine)

        with pytest.raises(IrvinValidationError, match="file path cannot be empty"):
            await api.validate_write("", "content")

    @pytest.mark.asyncio
    async def test_validate_write_empty_content_raises_error(self, mock_engine):
        """validate_write raises error on empty content."""
        api = GuardianAPI(mock_engine)

        with pytest.raises(IrvinValidationError, match="content cannot be empty"):
            await api.validate_write("test.rs", "")

    @pytest.mark.asyncio
    async def test_list_rules_success(self, mock_engine):
        """list_rules returns a list of GuardianRule instances."""
        mock_engine.list_guardian_rules.return_value = json.dumps({
            "rules": [
                {
                    "id": "no-unwrap",
                    "description": "Blocks unwrap",
                    "severity": "error",
                    "source": "yaml",
                    "pattern": {"type": "regex", "pattern": "\\.unwrap\\(\\)"},
                },
                {
                    "id": "memory_rule_1",
                    "description": "Learned rule",
                    "severity": "warning",
                    "source": "learned",
                    "pattern": {"type": "regex", "pattern": "foo"},
                },
            ],
            "count": 2,
        })

        api = GuardianAPI(mock_engine)
        result = await api.list_rules()

        assert len(result) == 2
        assert all(isinstance(r, GuardianRule) for r in result)
        assert result[0].id == "no-unwrap"
        assert result[1].source == "learned"
        mock_engine.list_guardian_rules.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_list_rules_empty(self, mock_engine):
        """list_rules returns empty list when no rules."""
        mock_engine.list_guardian_rules.return_value = json.dumps({
            "rules": [],
            "count": 0,
        })

        api = GuardianAPI(mock_engine)
        result = await api.list_rules()

        assert result == []

    @pytest.mark.asyncio
    async def test_list_rules_invalid_json_raises_error(self, mock_engine):
        """list_rules raises error on invalid JSON."""
        mock_engine.list_guardian_rules.return_value = "invalid json {"

        api = GuardianAPI(mock_engine)

        with pytest.raises(IrvinInternalError, match="Failed to parse guardian rules"):
            await api.list_rules()

    @pytest.mark.asyncio
    async def test_add_rule_with_dict(self, mock_engine):
        """add_rule accepts a dictionary, validates it, and sends JSON to engine."""
        mock_engine.add_guardian_rule.return_value = json.dumps({
            "success": True,
            "total_rules": 5,
        })

        api = GuardianAPI(mock_engine)
        rule = {
            "id": "new-rule",
            "description": "New test rule",
            "severity": "warning",
            "pattern": {"type": "regex", "pattern": "test_pattern"},
            "file_glob": "*.rs",
            "enabled": True,
        }

        result = await api.add_rule(rule)

        assert result["success"] is True
        assert result["total_rules"] == 5
        mock_engine.add_guardian_rule.assert_awaited_once()

        call_arg = mock_engine.add_guardian_rule.call_args[0][0]
        parsed = json.loads(call_arg)
        assert parsed["id"] == "new-rule"

    @pytest.mark.asyncio
    async def test_add_rule_with_guardian_rule_instance(self, mock_engine):
        """add_rule accepts a GuardianRule instance directly."""
        mock_engine.add_guardian_rule.return_value = json.dumps({
            "success": True,
            "total_rules": 3,
        })

        api = GuardianAPI(mock_engine)
        rule = GuardianRule(
            id="typed-rule",
            description="Typed test rule",
            severity="error",
            pattern={"type": "regex", "pattern": r"\.unwrap\(\)"},
            file_glob="*.rs",
        )

        result = await api.add_rule(rule)

        assert result["success"] is True
        mock_engine.add_guardian_rule.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_add_rule_empty_dict_raises_error(self, mock_engine):
        """add_rule raises error on empty rule dict."""
        api = GuardianAPI(mock_engine)

        with pytest.raises(IrvinValidationError, match="rule cannot be empty"):
            await api.add_rule({})

    @pytest.mark.asyncio
    async def test_add_rule_invalid_severity_raises_error(self, mock_engine):
        """add_rule raises error on invalid severity."""
        api = GuardianAPI(mock_engine)
        rule = {
            "id": "test",
            "description": "Test",
            "severity": "critical",
            "pattern": {"type": "regex", "pattern": "test"},
        }

        with pytest.raises(IrvinValidationError, match="Invalid severity"):
            await api.add_rule(rule)

        mock_engine.add_guardian_rule.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_add_rule_missing_id_raises_error(self, mock_engine):
        """add_rule raises error when rule has no id."""
        api = GuardianAPI(mock_engine)
        rule = {
            "description": "Test",
            "severity": "error",
            "pattern": {"type": "regex", "pattern": "test"},
        }

        with pytest.raises(IrvinValidationError, match="Rule id cannot be empty"):
            await api.add_rule(rule)

    @pytest.mark.asyncio
    async def test_add_rule_invalid_json_response_raises_error(self, mock_engine):
        """add_rule raises error on invalid JSON response."""
        mock_engine.add_guardian_rule.return_value = "broken json {"

        api = GuardianAPI(mock_engine)
        rule = {
            "id": "test",
            "description": "Test",
            "severity": "error",
            "pattern": {"type": "regex", "pattern": "test"},
        }

        with pytest.raises(IrvinInternalError, match="Failed to parse add guardian rule"):
            await api.add_rule(rule)

    @pytest.mark.asyncio
    async def test_reload_success(self, mock_engine):
        """reload returns parsed result."""
        mock_engine.reload_guardian_rules.return_value = json.dumps({
            "success": True,
            "total_rules": 8,
        })

        api = GuardianAPI(mock_engine)
        result = await api.reload()

        assert result["success"] is True
        assert result["total_rules"] == 8
        mock_engine.reload_guardian_rules.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reload_invalid_json_raises_error(self, mock_engine):
        """reload raises error on invalid JSON response."""
        mock_engine.reload_guardian_rules.return_value = "invalid {"

        api = GuardianAPI(mock_engine)

        with pytest.raises(IrvinInternalError, match="Failed to parse reload guardian rules"):
            await api.reload()


class TestGuardianAPIIntegration:
    """Integration tests for GuardianAPI with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_validate_diff_with_multiple_issues(self):
        """Test validation result with errors, warnings, and violations."""
        mock_error1 = Mock()
        mock_error1.line = 10
        mock_error1.column = 5
        mock_error1.severity = "error"
        mock_error1.message = "type mismatch"
        mock_error1.source = "rustc"
        mock_error1.code = "E0308"

        mock_error2 = Mock()
        mock_error2.line = 25
        mock_error2.column = 0
        mock_error2.severity = "error"
        mock_error2.message = "undefined symbol"
        mock_error2.source = "rustc"
        mock_error2.code = "E0425"

        mock_warning = Mock()
        mock_warning.line = 15
        mock_warning.column = 3
        mock_warning.severity = "warning"
        mock_warning.message = "unused variable"
        mock_warning.source = "rustc"
        mock_warning.code = "W0001"

        mock_result = Mock()
        mock_result.is_safe = False
        mock_result.new_errors = [mock_error1, mock_error2]
        mock_result.new_warnings = [mock_warning]
        mock_result.guardian_violations = [
            "no-unwrap: .unwrap() detected at line 12",
            "no-hardcoded-secrets: potential secret at line 30",
        ]
        mock_result.suggested_fix = "Replace .unwrap() with proper error handling"

        mock_engine = Mock()
        mock_engine.validate_diff = AsyncMock(return_value=mock_result)

        api = GuardianAPI(mock_engine)
        result = await api.validate_diff("--- a/src/main.rs\n+++ b/src/main.rs\n@@ ...")

        assert isinstance(result, ValidationResult)
        assert result.is_safe is False
        assert len(result.new_errors) == 2
        assert result.new_errors[0].code == "E0308"
        assert result.new_errors[1].code == "E0425"
        assert len(result.new_warnings) == 1
        assert len(result.guardian_violations) == 2
        assert "Replace .unwrap()" in result.suggested_fix

    @pytest.mark.asyncio
    async def test_list_add_reload_workflow(self):
        """Test complete workflow: list rules, add rule, reload."""
        mock_engine = Mock()

        mock_engine.list_guardian_rules = AsyncMock(
            side_effect=[
                json.dumps({"rules": [
                    {"id": "existing", "description": "Existing", "severity": "error",
                     "pattern": {"type": "regex", "pattern": "test"}},
                ], "count": 1}),
                json.dumps({"rules": [
                    {"id": "existing", "description": "Existing", "severity": "error",
                     "pattern": {"type": "regex", "pattern": "test"}},
                    {"id": "new-rule", "description": "New rule", "severity": "warning",
                     "pattern": {"type": "regex", "pattern": "new_pattern"}},
                ], "count": 2}),
            ]
        )

        mock_engine.add_guardian_rule = AsyncMock(
            return_value=json.dumps({"success": True, "total_rules": 2})
        )

        mock_engine.reload_guardian_rules = AsyncMock(
            return_value=json.dumps({"success": True, "total_rules": 2})
        )

        api = GuardianAPI(mock_engine)

        # List initial rules
        initial_rules = await api.list_rules()
        assert len(initial_rules) == 1
        assert isinstance(initial_rules[0], GuardianRule)

        # Add a new rule
        new_rule = {
            "id": "new-rule",
            "description": "New rule",
            "severity": "warning",
            "pattern": {"type": "regex", "pattern": "new_pattern"},
            "file_glob": "*.py",
            "enabled": True,
        }
        add_result = await api.add_rule(new_rule)
        assert add_result["success"] is True

        # List updated rules
        updated_rules = await api.list_rules()
        assert len(updated_rules) == 2

        # Reload rules from disk
        reload_result = await api.reload()
        assert reload_result["success"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
