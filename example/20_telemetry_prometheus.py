"""
Telemetry: publish Prometheus metrics from an Irvin session.

Compresses a short conversation with the local ONNX pipeline, records the
measured latency, token savings, ratio, and integrity into the telemetry
registry, then records the provider-side signals a paid run would produce.
The registry is scraped before and after, so counter movement is observed
rather than assumed.

Setup:
    irvin init

Run:
    python 20_telemetry_prometheus.py [workspace]

No provider key is needed: compression runs locally and the provider
signals are recorded by hand, which makes this a cheap way to test
dashboards and alert rules. get_metrics() scrapes in process; to expose an
HTTP endpoint for a Prometheus server, set IRVIN_TELEMETRY_PORT before the
engine starts. OTLP export is a separate channel (IRVIN_OTLP_ENDPOINT).
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from irvin import CompressionResult, irvin_session

MESSAGES = [
    {"role": "system", "content": "You are a careful code reviewer."},
    {"role": "user", "content": "The discount helper treats percent as a fraction instead of 0-100."},
    {"role": "assistant", "content": "That is unit confusion: divide percent by 100 before multiplying, and add a test for 20% off 100."},
    {"role": "user", "content": "Also check that the caller passes whole percentages."},
]

KEYWORDS = ("compression", "integrity", "llm", "cache", "web_search", "fallback")


def samples(text: str) -> dict[str, float]:
    """Parse Prometheus sample lines into series identity -> value."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            values[parts[0]] = float(parts[1])
        except ValueError:
            continue
    return values


def kinds(text: str) -> dict[str, str]:
    """Map metric family names to their declared Prometheus type."""
    result: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            parts = line.split()
            if len(parts) >= 4:
                result[parts[2]] = parts[3]
    return result


async def main() -> None:
    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

    async with irvin_session(workspace) as session:
        telemetry = session.telemetry

        health = telemetry.get_health()
        print(f"Status: {health.get('status')}  operational={health.get('is_operational')}")
        print(f"Uptime: {health.get('uptime_seconds', health.get('uptime', 0))}s")
        for name, available in health.get("subsystems", {}).items():
            print(f"  {name:16} {available}")

        before = samples(telemetry.get_metrics()["prometheus_format"])

        started = time.perf_counter()
        result = CompressionResult.from_json(await session.compress(MESSAGES))
        latency_ms = (time.perf_counter() - started) * 1000.0

        print(
            f"\nCompression: {result.original_tokens} -> {result.compressed_tokens} tokens, "
            f"saved {result.tokens_saved}, ratio {result.compression_ratio:.3f}, "
            f"integrity {result.integrity_score:.3f}, {latency_ms:.1f}ms"
        )

        recorded_compression = telemetry.record_compression(
            latency_ms=latency_ms,
            tokens_saved=max(0, result.tokens_saved),
            ratio=min(max(result.compression_ratio, 0.0), 1.0),
            integrity=min(max(result.integrity_score, 0.0), 1.0),
            variant="baseline",
        )
        print(f"Recorded compression: {recorded_compression}")

        # Provider-side signals, recorded by hand rather than paid for.
        recorded = [
            telemetry.record_llm_call("openrouter", "success", 820.0),
            telemetry.record_llm_call("openrouter", "error", 1500.0),
            telemetry.record_cache_hit("openrouter", 1200),
            telemetry.record_cache_write("openrouter", 400),
            telemetry.record_web_search("openrouter", 2, 0.004),
            telemetry.record_fallback(),
        ]
        print(f"Recorded provider signals: {sum(recorded)}/{len(recorded)}")

        after_text = telemetry.get_metrics()["prometheus_format"]
        after = samples(after_text)

        by_kind: dict[str, int] = {}
        for kind in kinds(after_text).values():
            by_kind[kind] = by_kind.get(kind, 0) + 1
        print(f"\nMetric families: {sum(by_kind.values())}  {by_kind}")

        moved = {
            name: (before.get(name, 0.0), value)
            for name, value in after.items()
            if value != before.get(name, 0.0)
        }
        interesting = sorted(n for n in moved if any(k in n for k in KEYWORDS))
        print(f"Changed series: {len(moved)}; showing {len(interesting[:12])} of interest")
        for name in interesting[:12]:
            old, new = moved[name]
            print(f"  {name}  {old:g} -> {new:g}")

        print("\nExposition format (first lines):")
        for line in after_text.splitlines()[:8]:
            print(f"  {line}")

    if not recorded_compression:
        raise SystemExit("record_compression returned False.")
    if not moved:
        raise SystemExit("No series changed; telemetry may be disabled in this build.")


if __name__ == "__main__":
    asyncio.run(main())
