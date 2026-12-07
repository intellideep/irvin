# Risk Assessment

The Risk API measures the blast radius of code changes. You use it to score mutations from 0 to 100, enforce human approval gates, and stop autonomous agents from touching protected branches or critical dependencies.

## Quickstart

Open a session, evaluate a file, and check if the change needs human approval.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        assessment = await session.risk.evaluate("src/auth.py")
        
        print(f"Score: {assessment.score}/100")
        print(f"Tier: {assessment.tier.value}")
        
        if assessment.approval_required:
            print("Stop. Human approval needed before applying this change.")

asyncio.run(main())
```

The engine analyzes the code graph, LSP diagnostics, and Git branch protection rules to generate this score instantly.

## Targeted Evaluation

Evaluating an entire file is useful for bulk checks. When you know exactly which lines an agent modified, pass them to `modified_lines` for a faster, highly focused assessment.

```python
async with irvin_session() as session:
    assessment = await session.risk.evaluate(
        file_path="src/payments/gateway.py",
        modified_lines=[42, 43, 44, 50]
    )
    
    print(f"Blast radius: {assessment.blast_radius} dependent nodes")
    print(f"Approval required: {assessment.approval_required}")
    print(f"Justification required: {assessment.justification_required}")
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `file_path` | `str` | Yes | — | Path relative to the workspace root. Must be non-empty. |
| `modified_lines` | `list[int]` or `None` | No | `None` | 1-based line numbers being changed. Must all be positive integers. |

Line numbers must be positive integers (1-based). Passing `0` or a negative number raises `IrvinValidationError` before reaching the Rust layer.

## The RiskAssessment Object

Every evaluation returns a `RiskAssessment` dataclass. It tells you exactly why a change was flagged and what the downstream impact is.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `score` | `int` | Composite risk score from 0 to 100. |
| `tier` | `RiskTier` | Classification bucket (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`). |
| `blast_radius` | `int` | Number of dependent nodes in the code graph affected by this change. |
| `approval_required` | `bool` | `True` if the tier mandates human review before merging. |
| `justification_required` | `bool` | `True` if the developer must provide a written reason for the change. |
| `signals` | `list[dict[str, Any]]` | Individual risk factors that contributed to the final score. |
| `guardian_violations` | `list[str]` | Security or style rules broken by the proposed change. |

### Computed properties

| Property | Returns | Purpose |
| :--- | :--- | :--- |
| `is_critical` | `bool` | `True` when the assessment falls in the `CRITICAL` tier. |

Use `.to_dict()` on any assessment if you need the raw dictionary form for JSON serialization or logging.

### Checking for critical changes

Use the convenience properties to write clean conditional logic in your agent loops.

```python
if assessment.is_critical:
    await notify_tech_lead(assessment.signals)
    
if assessment.tier.value == "high":
    await session.github.create_pr(
        title="High-risk auth refactor",
        body="Requires manual review.",
        head="feature/auth",
        base="main",
        draft=True
    )
```

> 🟢 **Tip:** Access the tier name as a lowercase string via `assessment.tier.value` (e.g., `"low"`, `"medium"`, `"high"`, `"critical"`). Use `assessment.tier == RiskTier.HIGH` for enum comparisons.

## Risk Tiers

The engine maps the numeric score into four distinct tiers. Each tier dictates the approval workflow.

| Tier | Score Range | Workflow |
| :--- | :--- | :--- |
| **LOW** | 0 - 40 | Auto-approve. Safe for autonomous agent commits. |
| **MEDIUM** | 41 - 70 | Smart approval. May require confirmation in strict CI pipelines. |
| **HIGH** | 71 - 90 | Explicit approval required. Blocks auto-merge. |
| **CRITICAL** | 91 - 100 | Approval plus written justification required. |

### The RiskTier enum

```python
from irvin.types import RiskTier

# Direct enum comparison
if assessment.tier == RiskTier.CRITICAL:
    print("Emergency: this change requires written justification")

# String comparison via .value
if assessment.tier.value == "high":
    print("Blocking auto-merge")
```

## Risk Signals

The `signals` list contains individual dictionaries describing each risk factor that contributed to the score. Common signals include blast radius from the code graph, symbol impact from LSP data, latent technical debt, protected branch status, and Guardian rule violations.

```python
for signal in assessment.signals:
    print(f"Signal: {signal.get('description', 'unknown')}")
    print(f"  Contribution: {signal.get('contribution', 0)} points")
```

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: file_path cannot be empty` | Passed an empty string or whitespace. | Provide a valid path relative to the workspace root. |
| `IrvinValidationError: Invalid line number: {line}. Must be a positive integer` | Passed `0` or a negative integer in `modified_lines`. | Use 1-based positive integers for line numbers. |
| `IrvinBaseError: Risk subsystem unavailable` | The code graph or LSP provider failed to initialize. | Check `session.health()` to verify subsystem status. |

## Full Reference

```python
class RiskAPI:
    async def evaluate(
        self, 
        file_path: str, 
        modified_lines: list[int] | None = None
    ) -> RiskAssessment: ...

@dataclass
class RiskAssessment:
    score: int
    tier: RiskTier
    blast_radius: int
    approval_required: bool
    justification_required: bool
    signals: list[dict[str, Any]]
    guardian_violations: list[str]
    
    @property
    def is_critical(self) -> bool: ...
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RiskAssessment: ...
    
    def to_dict(self) -> dict[str, Any]: ...

class RiskTier(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
```

## Production Checklist

Before letting autonomous agents commit code to your repository, verify these items:

* [ ] You check `assessment.approval_required` before calling `session.git.commit()`.
* [ ] You route `CRITICAL` tier changes to a human-in-the-loop queue or draft pull request.
* [ ] You log `assessment.signals` to your telemetry dashboard to track why agents trigger high-risk alerts.
* [ ] You pass exact `modified_lines` when evaluating agent diffs to reduce false positives from untouched legacy code.
* [ ] You handle `IrvinBaseError` gracefully if the code graph is still indexing during the first few seconds of a session.
* [ ] You use `assessment.to_dict()` when piping risk data into external analytics or JSON APIs.
* [ ] You combine risk evaluation with Guardian validation to enforce both structural and rule-based safety checks.

## What to read next

* [Guardian API](guardian.md): Enforce hard regex and AST blocks before the Risk API even calculates a score.
* [Git API](git.md): Learn how to automatically push safe `LOW` risk changes and hold `HIGH` risk changes in a staging branch.
* [Loops](loops.md): See how autonomous loops use risk scores to decide whether to self-correct or abort an iteration.
* [Code Graph](graph.md): Understand the dependency mapping that powers blast radius calculations.
* [GitHub API](github.md): Open draft PRs automatically for `HIGH` and `CRITICAL` tier changes.
