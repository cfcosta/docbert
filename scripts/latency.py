"""Report p50, nearest-rank p99 and the maximum for timings and score errors."""

import itertools
import math
import statistics
from bisect import bisect_left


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


def error_summary(histogram):
    """Summarize absolute errors without expanding millions of entries."""
    values = sorted(histogram)
    cumulative = list(itertools.accumulate(histogram[v] for v in values))
    count = cumulative[-1]

    def rank(n):
        return values[bisect_left(cumulative, n)]

    return {
        "samples": count,
        "p50": (rank((count + 1) // 2) + rank(count // 2 + 1)) / 2,
        "p99": rank((99 * count + 99) // 100),
        "p100": values[-1],
        "frequencies": [[v, histogram[v]] for v in values],
    }
