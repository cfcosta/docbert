"""Check lengths, byte totals and all timings in the Ward readback probes."""

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts"))
from bench_fixture import read_report
from latency import percentiles_ms


def verify(rows, expected):
    size = expected["submission"]
    chunks = tokens = dense = packed = pooled = peak = 0
    comparisons = {label: [] for label in ("control_ns", "packed_ns")}
    if any("direct_ns" in row for row in rows):
        comparisons["direct_ns"] = []
    digests = []
    for i, row in enumerate(rows):
        ns = row["lengths"]
        width = row["padded"]
        if (
            not ns
            or len(ns) > size
            or (i < len(rows) - 1 and len(ns) != size)
            or max(ns) != width
            or not all(type(n) is int and 0 < n <= 300 for n in ns)
        ):
            raise ValueError(f"invalid lengths for submission {i}")
        if len(bytes.fromhex(row["blake3"])) != 32:
            raise ValueError("invalid digest")
        digests.append(row["blake3"])
        chunks += len(ns)
        tokens += sum(ns)
        pooled += sum(min(n, (n + 1) // 2 + 1) for n in ns)
        dense += 4 * len(ns) * width * (128 + width)
        selected = 4 * sum(n * 128 + n * (n - 1) // 2 for n in ns)
        packed += selected
        peak = max(peak, selected + 4 + 8 * len(ns))
        for label, pairs in comparisons.items():
            times = row[label]
            if len(times) != 4 or any(type(t) is not int or t <= 0 for t in times):
                raise ValueError(f"invalid {label} timings for submission {i}")
            # Each row runs ABBA or BAAB. Retain both observations per arm.
            order = ("abba", "baab")[i % 2]
            for start in (0, 2):
                pairs.append(
                    dict(
                        zip(
                            order[start : start + 2],
                            times[start : start + 2],
                            strict=True,
                        )
                    )
                )
    for key, value in {
        "chunks": chunks,
        "tokens": tokens,
        "dense_bytes": dense,
        "packed_bytes": packed,
        "pooled_rows": pooled,
    }.items():
        if value != expected[key]:
            raise ValueError(f"changed {key}: {value} versus {expected[key]}")
    result = {
        "submissions": len(rows),
        "d2h_bytes": [dense, packed + 4 * len(rows)],
        "plan_bytes": 8 * chunks,
        "peak_scratch_bytes": peak,
    }
    for label, pairs in comparisons.items():
        ratios = [p["a"] / p["b"] for p in pairs]
        result[label] = {
            "latency": {
                side: percentiles_ms((p[side] for p in pairs), ns=True) for side in "ab"
            },
            "median_speedup": statistics.median(ratios),
            "wins": sum(r > 1 for r in ratios),
        }
    return result, digests


def main():
    shapes = read_report(HERE.parent / "encoder/shapes.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=shapes)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    first = None
    for path in args.paths:
        result, digests = verify(read_report(path), shapes[args.dataset])
        if first is None:
            first = digests
        elif first != digests:
            raise ValueError("changed Ward inputs across runs")
        print(path.name, json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
