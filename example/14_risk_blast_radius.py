"""
Risk assessment: measure blast radius before merging a change.

Writes a small package where one public function is used by several
modules, proposes a change to that function, indexes the code graph,
and asks session.risk to evaluate the modified lines. The report shows
blast radius, risk tier, approval requirements, signals, and Guardian
violations.

Setup:
    irvin init
    irvin guardian init

Run:
    python 14_risk_blast_radius.py [workspace]

No LLM is involved. Demo files are written to <workspace>/risk_demo
and left in place. Use a scratch workspace if you do not want them.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from irvin import irvin_session

DEMO_DIR = "risk_demo"
TARGET = f"{DEMO_DIR}/pricing.py"

FILES = {
    "__init__.py": "",
    "pricing.py": '''\
API_KEY = "demo-secret-123456"


def apply_discount(price: float, percent: float) -> float:
    """Apply a percentage discount."""
    return price - price * percent
''',
    "cart.py": '''\
from .pricing import apply_discount


def cart_total(items: list[float]) -> float:
    return sum(apply_discount(price, 10) for price in items)
''',
    "checkout.py": '''\
from .cart import cart_total


def checkout(items: list[float]) -> float:
    return cart_total(items)
''',
    "reports.py": '''\
from .pricing import apply_discount


def report(items: list[float]) -> list[float]:
    return [apply_discount(price, 5) for price in items]
''',
    "api.py": '''\
from .pricing import apply_discount


def api_total(price: float) -> float:
    return apply_discount(price, 20)
''',
    "cli.py": '''\
from .api import api_total


def main() -> None:
    print(api_total(100))
''',
    "audit.py": '''\
from .reports import report


def audit(items: list[float]) -> list[float]:
    return report(items)
''',
}


async def main() -> None:
    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    demo = workspace / DEMO_DIR
    demo.mkdir(exist_ok=True)

    for name, content in FILES.items():
        (demo / name).write_text(content, encoding="utf-8")

    async with irvin_session(workspace) as session:
        health = session.health()
        lsp_info = health.get("subsystems", {}).get("lsp", {})
        lsp_available = bool(lsp_info.get("available", False))
        if not lsp_available:
            detail = lsp_info.get("reason") or lsp_info.get("error") or "pyright-langserver not found"
            print(f"⚠ LSP not available ({detail}).")

        rules = await session.guardian.list_rules()
        if not any(rule.id == "no-hardcoded-secrets" for rule in rules):
            raise SystemExit(
                "Guardian rule no-hardcoded-secrets is missing. "
                "Run: irvin guardian init"
            )

        indexed = await session.graph.index_repository(["py"])
        print(f"Indexed {indexed} Python files for dependency analysis.")

        lines = (demo / "pricing.py").read_text(encoding="utf-8").splitlines()
        modified_lines = [
            number
            for number, line in enumerate(lines, start=1)
            if "def apply_discount" in line or "API_KEY" in line
        ]

        assessment = await session.risk.evaluate(TARGET, modified_lines)

        print(f"\nFile:                  {TARGET}")
        print(f"Modified lines:        {modified_lines}")
        print(f"Score:                 {assessment.score}")
        print(f"Tier:                  {assessment.tier.value}")
        print(f"Blast radius:          {assessment.blast_radius}")
        print(f"Approval required:     {assessment.approval_required}")
        print(f"Justification required:{assessment.justification_required}")

        print("\nSignals:")
        for signal in assessment.signals:
            print(f"  - {signal.get('description', signal)}")

        if assessment.blast_radius == 0:
            raise SystemExit(
                "No dependents were found. Graph indexing may have failed."
            )


if __name__ == "__main__":
    asyncio.run(main())
