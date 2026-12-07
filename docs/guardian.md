# Guardian

The Guardian intercepts code changes before they hit your disk. It validates diffs and file writes against regex patterns, AST queries, and LSP diagnostics. You use it to block unsafe AI edits and enforce team coding standards.

## Quickstart

Open a session, generate a diff, and ask the Guardian if it is safe to apply.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        diff = "--- a/src/auth.py\n+++ b/src/auth.py\n@@ -1,3 +1,3 @@\n def login():\n-    pass\n+    password = 'hardcoded123'"

        # Returns a ValidationResult directly
        result = await session.guardian.validate_diff(diff)

        if result.is_safe:
            print("Safe to apply.")
        else:
            print(f"Blocked! {result.total_issues} issues found.")

asyncio.run(main())
```

The Guardian pipeline runs three checks in sequence: diff parsing, LSP diagnostic comparison, and Guardian rule matching. If any check fails, the change is rejected before it ever reaches your filesystem.

## Validating changes

You have two validation methods depending on whether you are applying a patch or replacing an entire file. Both return fully typed `ValidationResult` objects directly.

### Validating a diff

```python
from irvin.types import Diagnostic

result = await session.guardian.validate_diff(diff_text)

for error in result.new_errors:
    print(f"Line {error.line}: {error.message}")

for warning in result.new_warnings:
    print(f"Line {warning.line}: {warning.message}")

# Each violation is already a formatted, multi-line string with file,
# line, message, severity, and suggested fix. Print it directly.
for violation in result.guardian_violations:
    print(violation)
```

### Validating a full file write

```python
result = await session.guardian.validate_write(
    file="src/auth.py",
    content="def login():\n    password = 'secret'\n"
)

if not result.is_safe:
    print(f"Blocked with {result.error_count} errors")
    
if result.suggested_fix:
    print(f"Guardian suggests: {result.suggested_fix}")
```

### ValidationResult properties

Every validation call returns a `ValidationResult` dataclass. It tells you exactly why a change was rejected.

| Property | Type | Purpose |
| :--- | :--- | :--- |
| `is_safe` | `bool` | `True` if the change introduces zero errors and zero rule violations. |
| `new_errors` | `list[Diagnostic]` | LSP errors introduced by the change. |
| `new_warnings` | `list[Diagnostic]` | LSP warnings introduced by the change. |
| `guardian_violations` | `list[str]` | Formatted, multi-line strings detailing each violation with file path, line number, message, severity, and suggested fix. Ready to print directly. |
| `suggested_fix` | `str` or `None` | An auto-generated patch to fix the violations. |
| `error_count` | `int` *(property)* | Number of new LSP errors. |
| `warning_count` | `int` *(property)* | Number of new LSP warnings. |
| `violation_count` | `int` *(property)* | Number of Guardian rule violations. |
| `total_issues` | `int` *(property)* | Sum of errors + warnings + violations. |

## Managing rules

Rules live in `.irvin/guardian_rules.yaml`. You can list, add, and reload them on the fly.

### Listing active rules

```python
rules = await session.guardian.list_rules()

for rule in rules:
    print(f"[{rule.severity}] {rule.id}: {rule.description}")
    print(f"  Source: {rule.source}")
    print(f"  Enabled: {rule.enabled}")
```

Returns a list of `GuardianRule` dataclass instances.

### Adding a new rule

Pass a dictionary or a typed `GuardianRule` object. The engine validates the rule structure, persists it to YAML, and reloads immediately.

```python
# Option A: raw dictionary
new_rule = {
    "id": "no-eval",
    "description": "Blocks eval() to prevent code injection",
    "severity": "error",
    "pattern": {"type": "regex", "pattern": "\\beval\\s*\\("},
    "file_glob": "*.py",
    "enabled": True
}

result = await session.guardian.add_rule(new_rule)
print(f"Total rules now: {result.get('total_rules')}")
```

```python
from irvin.guardian import GuardianRule

# Option B: typed dataclass with built-in validation
typed_rule = GuardianRule(
    id="no-eval",
    description="Blocks eval() to prevent code injection",
    severity="error",
    pattern={"type": "regex", "pattern": r"\beval\s*\("},
    file_glob="*.py"
)

# Same method accepts both dict and GuardianRule
result = await session.guardian.add_rule(typed_rule)
print(f"Total rules now: {result.get('total_rules')}")
```

> 🟢 **Tip:** When you pass a `GuardianRule` dataclass, the SDK calls its built-in `validate()` method before sending it to the engine. This catches missing fields and invalid patterns early with clear `IrvinValidationError` messages.

### GuardianRule fields

| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `str` | *(required)* | Unique rule identifier. |
| `description` | `str` | *(required)* | Human-readable explanation of what the rule blocks. |
| `severity` | `str` | `"warning"` | `error`, `warning`, or `info`. |
| `pattern` | `dict[str, Any]` | `{}` | Pattern definition with `type` (`regex` or `ast`) and the pattern itself. |
| `file_glob` | `str` or `None` | `None` | File glob pattern to restrict the rule (e.g., `"*.py"`). |
| `suggested_fix` | `str` or `None` | `None` | Remediation guidance shown when the rule triggers. |
| `enabled` | `bool` | `True` | Whether the rule is active. |
| `source` | `str` | `"yaml"` | Origin of the rule (`yaml` or `memory`). |

### Reloading from disk

If you edit the YAML file manually, tell the engine to reload it.

```python
result = await session.guardian.reload()
print(f"Reloaded {result.get('total_rules')} rules")
```

## Default rules template

When you run `irvin guardian init`, the CLI writes this template to `.irvin/guardian_rules.yaml`:

| Rule ID | Severity | What it catches |
| :--- | :--- | :--- |
| `no-unwrap` | `error` | `.unwrap()` calls in Rust |
| `no-println-prod` | `warning` | `println!` macro usage |
| `max-function-lines` | `warning` | Functions exceeding 50 lines |
| `no-hardcoded-secrets` | `error` | Hardcoded passwords, API keys, tokens |

You can customize this template or start fresh with your own rules.

## Common errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: diff cannot be empty` | Passed an empty string to `validate_diff`. | Ensure your diff string contains valid unified diff headers. |
| `IrvinValidationError: file path cannot be empty` | Passed an empty string to `validate_write`. | Provide a valid relative file path. |
| `IrvinValidationError: content cannot be empty` | Passed empty content to `validate_write`. | Provide the complete new file content. |
| `IrvinValidationError: Rule id cannot be empty` | Added a rule without an `id` field. | Provide a unique string identifier for every rule. |
| `IrvinValidationError: Rule description cannot be empty` | Added a rule without a `description`. | Describe what the rule blocks. |
| `IrvinValidationError: Invalid pattern type` | Used a pattern type other than `regex` or `ast`. | Set `pattern.type` to exactly `"regex"` or `"ast"`. |
| `IrvinValidationError: Invalid severity` | Used a severity other than `error`, `warning`, or `info`. | Stick to the three allowed severity strings. |
| `IrvinValidationError: Regex pattern must include a 'pattern' field` | Regex rule missing the actual pattern. | Add `"pattern": "your-regex"` inside the pattern dict. |
| `IrvinValidationError: AST pattern must include a 'query' field` | AST rule missing the tree-sitter query. | Add `"query": "(...)"` inside the pattern dict. |

## Full reference

```python
class GuardianAPI:
    async def validate_diff(self, diff: str) -> ValidationResult: ...
    
    async def validate_write(
        self, 
        file: str, 
        content: str
    ) -> ValidationResult: ...
    
    async def list_rules(self) -> list[GuardianRule]: ...
    
    async def add_rule(
        self, 
        rule: dict[str, Any] | GuardianRule
    ) -> dict[str, Any]: ...
    
    async def reload(self) -> dict[str, Any]: ...

@dataclass
class ValidationResult:
    is_safe: bool
    new_errors: list[Diagnostic]
    new_warnings: list[Diagnostic]
    guardian_violations: list[str]
    suggested_fix: str | None
    
    @property
    def error_count(self) -> int: ...
    
    @property
    def warning_count(self) -> int: ...
    
    @property
    def violation_count(self) -> int: ...
    
    @property
    def total_issues(self) -> int: ...

@dataclass
class GuardianRule:
    id: str
    description: str
    severity: str
    pattern: dict[str, Any]
    file_glob: str | None = None
    suggested_fix: str | None = None
    enabled: bool = True
    source: str = "yaml"
    
    def validate(self) -> None: ...
    
    def to_dict(self) -> dict[str, Any]: ...
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardianRule: ...
```

## Production checklist

Before trusting the Guardian to block autonomous agent edits, verify:

* [ ] You initialized default rules using `irvin guardian init` in your CI/CD pipeline.
* [ ] You check `result.is_safe` before calling `session.lsp.apply_diff()`.
* [ ] You log `result.guardian_violations` to your telemetry dashboard to track agent behavior. Each entry is a pre-formatted multi-line string that can be written as-is.
* [ ] You committed `.irvin/guardian_rules.yaml` to Git so the whole team shares the same constraints.
* [ ] You handle `IrvinGuardianError` in your agent loops to trigger self-correction instead of crashing.
* [ ] You use `result.total_issues` in your alerting thresholds to detect systemic rule violations.
* [ ] You call `reload()` after any manual edit to the YAML file in long-running daemons.

## What to read next

* [Risk API](risk.md): Evaluate the blast radius of a change before sending it to the Guardian.
* [LSP API](lsp.md): Apply the diff safely once the Guardian gives the green light.
* [Agents](agent.md): See how agents automatically catch Guardian violations and rewrite their own code.
* [CLI Reference](cli.md): Use `irvin guardian init`, `list`, `validate`, and `add` commands for rule administration.
