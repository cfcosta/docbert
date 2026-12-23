"""Summarize individual timed calls, keeping the slowest observation."""

import math
import statistics


def percentiles_ms(samples, *, ns=False):
    """Median, nearest-rank p99 and maximum over one pool of timed calls."""
    ordered = list(samples)
    if not ordered or any(
        type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in ordered
    ):
        raise ValueError("missing or invalid latency sample")
    ordered.sort()
    n = len(ordered)
    unit = 1_000_000 if ns else 1
    return {
        "samples": n,
        "p50_ms": statistics.median(ordered) / unit,
        "p99_ms": ordered[(99 * n - 1) // 100] / unit,
        "p100_ms": ordered[-1] / unit,
    }
