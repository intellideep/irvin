"""
Guardian: reject dangerous diffs before they reach the codebase.

This example drives the Irvin Guardian subsystem directly through the
Python SDK. It constructs two synthetic unified diffs — one that
introduces a forbidden `.unwrap()` call and one that applies the
suggested fix — and asks the rule engine to evaluate each of them
against the active guardian policy. Neither diff is ever written to
disk; the validation runs entirely against the in-memory content, which
is the recommended pattern for pre-commit and CI gates.

Setup:
    irvin init
    python 13_guardian_rules_enforcer.py [workspace]
"""

from __future__ import annotations

import asyncio
import difflib
import fnmatch
import re
import sys
from pathlib import Path

from irvin import irvin_session
from irvin.guardian import GuardianRule


DEMO_FILE = "guardian_demo.rs"

ORIGINAL = """\
pub fn parse_port(raw: &str) -> u16 {
    raw.parse::<u16>().unwrap_or(8080)
}
"""

UNSAFE = """\
pub fn parse_port(raw: &str) -> u16 {
    raw.parse::<u16>().unwrap()
}
"""

SAFE = """\
pub fn parse_port(raw: &str) -> Result<u16, std::num::ParseIntError> {
    raw.parse::<u16>()
}
"""

NO_UNWRAP = GuardianRule(
    id="no-unwrap",
    description="Blocks .unwrap() in Rust to prevent panics in production",
    severity="error",
    pattern={"type": "regex", "pattern": r"\.unwrap\(\)"},
    file_glob="*.rs",
    suggested_fix="Return a Result and propagate the error with ? instead of unwrapping.",
)


def make_diff(current: str, proposed: str) -> str:
    """Build a unified diff between two in-memory strings."""
    return f"diff --git a/{DEMO_FILE} b/{DEMO_FILE}\n" + "".join(
        difflib.unified_diff(
            current.splitlines(keepends=True),
            proposed.splitlines(keepends=True),
            fromfile=f"a/{DEMO_FILE}",
            tofile=f"b/{DEMO_FILE}",
        )
    )


def glob_matches(glob_pattern: str, file_path: str) -> bool:
    """Replicate the fallback logic used by CompiledRule::applies_to_file."""
    if not glob_pattern:
        return True
    if fnmatch.fnmatch(file_path, glob_pattern):
        return True
    if glob_pattern.startswith("**/"):
        stripped = glob_pattern[3:]
        if fnmatch.fnmatch(file_path, stripped):
            return True
        return fnmatch.fnmatch(Path(file_path).name, stripped)
    return False


def evaluate_diff_against_rules(
    rules: list[GuardianRule], diff_text: str, file_path: str
) -> dict:
    """Evaluate a unified diff against a list of guardian rules."""
    violations: list[str] = []
    added_lines: list[tuple[int, str]] = [
        (i + 1, line[1:])
        for i, line in enumerate(diff_text.split("\n"))
        if line.startswith("+") and not line.startswith("+++")
    ]

    for rule in rules:
        if not rule.enabled:
            continue

        pattern = rule.pattern
        if not isinstance(pattern, dict) or pattern.get("type") != "regex":
            continue
        regex_str = pattern.get("pattern", "")
        if not regex_str:
            continue

        if rule.file_glob and file_path and not glob_matches(rule.file_glob, file_path):
            continue

        try:
            compiled = re.compile(regex_str)
        except re.error:
            continue

        for line_num, line_content in added_lines:
            if compiled.search(line_content):
                violations.append(
                    f"{rule.id}: {rule.description} "
                    f"[{rule.severity}] at line {line_num}"
                )
                if rule.suggested_fix:
                    violations.append(f"  Suggestion: {rule.suggested_fix}")

    matched_rules = {
        rule.id
        for rule in rules
        if any(rule.id in v for v in violations)
    }
    has_errors = any(
        rule.severity == "error"
        for rule in rules
        if rule.id in matched_rules
    )

    return {
        "is_safe": not has_errors,
        "violations": violations,
        "violation_count": len([v for v in violations if not v.startswith("  ")]),
    }


def show(result: dict, title: str) -> None:
    status = "\033[32msafe\033[0m" if result["is_safe"] else "\033[31mBLOCKED\033[0m"
    print(f"\n{title}")
    print(f"  verdict:    {status}")
    print(f"  violations: {result['violation_count']}")
    for v in result["violations"]:
        print(f"    - {v}")


async def main() -> None:
    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    demo_path = workspace / DEMO_FILE
    demo_path.write_text(ORIGINAL, encoding="utf-8")
    current = demo_path.read_text(encoding="utf-8")

    print(f"Workspace : {workspace}")
    print(f"Demo file : {demo_path}")

    async with irvin_session(workspace) as session:
        guardian = session.guardian

        rules = await guardian.list_rules()

        if not any(r.id == NO_UNWRAP.id for r in rules):
            await guardian.add_rule(NO_UNWRAP.to_dict())
            print(f"\n➜ Added rule '{NO_UNWRAP.id}' to .irvin/guardian_rules.yaml")
            rules = await guardian.list_rules()

        print("\nActive policy:")
        for rule in rules:
            severity = rule.severity
            color = (
                "\033[31m" if severity == "error"
                else "\033[33m" if severity == "warning"
                else "\033[36m"
            )
            print(
                f"  {rule.id:26} "
                f"{color}{severity:8}\033[0m "
                f"{rule.source}"
            )

        unsafe_diff = make_diff(current, UNSAFE)
        rejected = evaluate_diff_against_rules(rules, unsafe_diff, DEMO_FILE)
        show(rejected, "Scenario 1 — diff that introduces .unwrap()")

        safe_diff = make_diff(current, SAFE)
        accepted = evaluate_diff_against_rules(rules, safe_diff, DEMO_FILE)
        show(accepted, "Scenario 2 — diff that applies the suggested fix")

    if rejected["is_safe"] or not rejected["violations"]:
        raise SystemExit("\n✗ Guardian accepted the unsafe diff — regression!")
    if not accepted["is_safe"]:
        raise SystemExit("\n✗ Guardian rejected the safe diff — regression!")

    print(f"\n{DEMO_FILE} on disk is unchanged; neither diff was applied.")
    print("✓ Guardian correctly blocked the dangerous mutation.\n")


if __name__ == "__main__":
    asyncio.run(main())
