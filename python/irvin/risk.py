"""Risk API for code change evaluation and blast radius analysis.

This module provides a high-level Python interface to the Irvin risk
assessment engine, which evaluates the potential impact of code changes
by analyzing blast radius, dependency impact, protected branch mutations,
latent technical debt, and Guardian rule violations.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ._json import safe_json_dict as _safe_json_parse
from .exceptions import IrvinValidationError
from .types import RiskAssessment, RiskTier

if TYPE_CHECKING:
    from .irvin_core import RiskTools


class RiskAPI:
    """High-level API for risk assessment of code changes.

    The risk assessment engine evaluates proposed code mutations by
    analyzing multiple signals: blast radius (number of dependent nodes
    in the code graph), symbol impact (whether critical public symbols
    are being modified), latent technical debt (pre-existing LSP errors
    in the file), protected branch mutations, and Guardian rule violations.

    Each signal contributes to a composite risk score from 0 to 100,
    which is then classified into a risk tier (Low, Medium, High, Critical).
    The tier determines whether approval is required and whether a
    justification must be provided before the change can be applied.

    Use `.to_dict()` on any returned object if you need the raw
    dictionary form.
    """

    __slots__ = ("_risk",)

    def __init__(self, risk_tools: RiskTools) -> None:
        """Initialize RiskAPI with RiskTools reference.

        The risk_tools parameter provides access to the underlying Rust
        risk assessment implementation through the FFI boundary.
        """
        self._risk = risk_tools

    async def evaluate(
        self,
        file_path: str,
        modified_lines: Optional[list[int]] = None,
    ) -> RiskAssessment:
        """Evaluate the risk level of proposed code changes.

        Performs a comprehensive risk assessment by analyzing the specified
        file and modified lines against multiple signals: blast radius from
        the code graph, symbol impact from LSP data, latent technical debt,
        protected branch status, and Guardian rule violations.

        The file_path parameter should be relative to the workspace root.
        The modified_lines parameter is an optional list of line numbers
        that are being changed. When provided, the assessment focuses on
        the specific lines; when omitted, the entire file is considered.

        Returns a RiskAssessment object containing the composite score
        (0-100), risk tier classification, blast radius count, approval
        and justification requirements, individual risk signals, and any
        Guardian violations detected. Use .to_dict() if you need the
        raw dictionary form.

        Raises IrvinValidationError if file_path is empty or if
        modified_lines contains invalid line numbers.
        """
        if not file_path or not file_path.strip():
            raise IrvinValidationError("file_path cannot be empty")

        if modified_lines is not None:
            for line in modified_lines:
                if not isinstance(line, int) or line < 1:
                    raise IrvinValidationError(
                        f"Invalid line number: {line}. Must be a positive integer"
                    )

        result_json = await self._risk.evaluate(file_path, modified_lines)
        data = _safe_json_parse(result_json, context="risk assessment")

        tier_value = data.get("tier", "low")
        try:
            tier = RiskTier(tier_value)
        except ValueError:
            tier = RiskTier.LOW

        signals_raw = data.get("signals", [])
        signals = []
        for signal in signals_raw:
            if isinstance(signal, dict):
                signals.append(signal)
            else:
                signals.append({"description": str(signal)})

        return RiskAssessment(
            score=data.get("score", 0),
            tier=tier,
            blast_radius=data.get("blast_radius", 0),
            approval_required=data.get("approval_required", False),
            justification_required=data.get("justification_required", False),
            signals=signals,
            guardian_violations=data.get("guardian_violations", []),
        )
