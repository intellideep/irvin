"""
Security audit: find secrets, panics, and injection risks before merge.

Writes three demo files that each contain a known vulnerability class,
ensures Guardian has the matching rules, and scans every file by feeding
it to the validator as an addition diff. Guardian's regex rules produce
the findings, and each rule's suggested_fix becomes the remediation text.
The file with the most severe finding is then passed to the risk engine
for a blast-radius assessment.

Setup:
    irvin init

Run:
    python 22_security_audit.py [workspace]

No provider key is needed: detection is deterministic regex matching
through Guardian, not an LLM. A read-only audit deliberately avoids
agent.run(), which edits files through the write pipeline. Demo files
are written to the workspace root and left in place.
"""

from __future__ import annotations

import asyncio
import difflib
import sys
from pathlib import Path

from irvin import IrvinBaseError, irvin_session
from irvin.guardian import GuardianRule

# Files live at the workspace root so the default "*.ext" globs match
# regardless of how the glob engine treats directory separators.
DEMO_FILES = {
    "audit_config.py": 'API_KEY = "sk-live-9f8e7d6c5b4a3210"\n',
    "audit_parser.rs": (
        "fn read_port(raw: &str) -> u16 {\n"
        "    raw.parse::<u16>().unwrap()\n"
        "}\n"
    ),
    "audit_db.py": (
        "def fetch_user(cursor, user_id):\n"
        '    cursor.execute(f"SELECT * FROM users WHERE id = {user_id}")\n'
        "    return cursor.fetchone()\n"
    ),
}

RULES = [
    GuardianRule(
        id="no-hardcoded-secrets",
        description="Detects hardcoded API keys, passwords, and tokens",
        severity="error",
        pattern={
            "type": "regex",
            "pattern": r'''(?i)(password|secret|api_key|apikey|token)\s*[:=]\s*['"][^'"]{8,}['"]''',
        },
        file_glob="**/*",
        suggested_fix="Load secrets from environment variables or a secret manager; never commit them.",
    ),
    GuardianRule(
        id="no-unwrap",
        description="Blocks .unwrap() in Rust to prevent panics in production",
        severity="error",
        pattern={"type": "regex", "pattern": r'''\.unwrap\(\)'''},
        file_glob="**/*.rs",
        suggested_fix="Propagate the error with ? and return a Result, or handle it with match.",
    ),
    GuardianRule(
        id="no-sql-injection",
        description="Blocks SQL built with f-strings or interpolation",
        severity="error",
        pattern={"type": "regex", "pattern": r'''(?i)\.execute\s*\(\s*f["']'''},
        file_glob="**/*.py",
        suggested_fix="Use parameterized queries with placeholders instead of string interpolation.",
    ),
]


def addition_diff(path: str, content: str) -> str:
    """Build a unified diff that treats the file as a pure addition."""
    return f"diff --git a/{path} b/{path}\n" + "".join(
        difflib.unified_diff(
            [],
            content.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def match_rule(violation: str, rules_by_id: dict[str, GuardianRule]):
    """Map a violation string back to the rule that produced it."""
    for rule_id, rule in rules_by_id.items():
        if (
            rule_id in violation
            or rule.description in violation
        ):
            return rule
    return None


async def main() -> None:
    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    for name, content in DEMO_FILES.items():
        (workspace / name).write_text(content, encoding="utf-8")

    async with irvin_session(workspace) as session:
        guardian = session.guardian

        # Make sure every audit rule is active before scanning.
        existing = {rule.id for rule in await guardian.list_rules()}
        for rule in RULES:
            if rule.id not in existing:
                await guardian.add_rule(rule)
        rules_by_id = {rule.id: rule for rule in await guardian.list_rules()}

        print(f"Active rules: {', '.join(sorted(rules_by_id))}")

        # Guardian intercepts changes, so each file is scanned as an addition.
        findings: list[tuple[str, str]] = []
        for name in DEMO_FILES:
            content = (workspace / name).read_text(encoding="utf-8")
            result = await guardian.validate_diff(addition_diff(name, content))
            for violation in result.guardian_violations:
                findings.append((name, violation))

        print(f"\nFindings: {len(findings)}")
        if not findings:
            raise SystemExit("No findings; the rules did not match the demo files.")

        by_severity: dict[str, int] = {}
        worst_file = None
        worst_rank = -1
        rank = {"error": 2, "warning": 1, "info": 0}

        print(f"\n{'SEVERITY':9} {'RULE':22} {'FILE':18} SUGGESTED FIX")
        print("-" * 78)
        for name, violation in findings:
            rule = match_rule(violation, rules_by_id)
            severity = rule.severity if rule else "unknown"
            rule_id = rule.id if rule else violation
            fix = rule.suggested_fix if rule and rule.suggested_fix else "(no fix recorded)"
            print(f"{severity:9} {rule_id:22} {name:18} {fix}")
            by_severity[severity] = by_severity.get(severity, 0) + 1
            if rule and rank.get(rule.severity, -1) > worst_rank:
                worst_rank = rank[rule.severity]
                worst_file = name

        print("\nSummary by severity:")
        for severity in sorted(by_severity):
            print(f"  {severity:9} {by_severity[severity]}")

        # Blast-radius view of the most severe finding.
        print(f"\nRisk assessment for {worst_file}:")
        try:
            assessment = await session.risk.evaluate(worst_file)
            print(f"  tier:              {assessment.tier.value}")
            print(f"  score:             {assessment.score}")
            print(f"  blast radius:      {assessment.blast_radius}")
            print(f"  approval required: {assessment.approval_required}")
        except IrvinBaseError as error:
            print(f"  unavailable: {error}")


if __name__ == "__main__":
    asyncio.run(main())
