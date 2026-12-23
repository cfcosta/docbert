"""Recompute published MCP quality and latency from --samples and BEIR.

Run with the original archive and one or more reports for that corpus.
No model, DocBERT executable or GPU is needed. Replaying the benchmark
is still required to validate the full response digests and dispatch.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

from scifact import DATASETS, read_archive


def check(row, key, value):
    if not math.isclose(row[key], value, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"{key} recorded {row[key]}, recomputed {value}")


def quality(row, corpus, judgments):
    ranked = row["ranked"]
    if ranked.keys() != judgments.keys():
        raise ValueError("expected exactly the full judged query set")
    check(row, "queries", len(judgments))
    hits = 0
    discounts = [1 / math.log2(rank + 1) for rank in range(1, 11)]
    recalls, gains = [], []
    for key, positives in judgments.items():
        docs = ranked[key]
        if (
            len(docs) > 10
            or len(set(docs)) != len(docs)
            or any(doc not in corpus for doc in docs)
        ):
            raise ValueError(f"invalid top ten for {key}")
        hits += len(docs)
        relevant = [i for i, doc in enumerate(docs) if doc in positives]
        recalls.append(len(relevant) / len(positives))
        ideal = sum(discounts[: len(positives)])
        gains.append(sum(discounts[i] for i in relevant) / ideal)
    if not hits:
        raise ValueError("empty run")
    check(row, "hits", hits)
    check(row, "recall10", statistics.mean(recalls))
    check(row, "ndcg10", statistics.mean(gains))


def latency(row, count):
    ns = sorted(row["elapsed_ns"])
    if len(ns) != count or any(type(n) is not int or n <= 0 for n in ns):
        raise ValueError("expected a positive integer time for every judged query")
    if not 0 < row["first_ms"] < math.inf:
        raise ValueError("invalid first request time")
    check(row, "p50", (ns[(count - 1) // 2] + ns[count // 2]) / 2e6)
    # Upper interpolation at p=0.95, including when count is a multiple of 20.
    check(row, "p95", ns[math.ceil((count - 1) * 95 / 100)] / 1e6)
    check(row, "total_ms", sum(ns) / 1e6)


def verify(report, corpus, judgments):
    historical = "baseline" in report
    responses = report["responses"]
    if historical:
        if report["modes"]["a"] != "original":
            raise ValueError("missing original build")
        baseline = report["baseline"]
        for key in (
            "collection",
            "dataset",
            "model",
            "model_files",
            "dtype",
            "device",
            "docs",
        ):
            if baseline[key] != report[key]:
                raise ValueError(f"historical comparison changed {key}")
        if baseline.get("model_id") != report.get("model_id"):
            raise ValueError("historical comparison changed model_id")
        for side, arm in (("a", baseline), ("b", report)):
            if arm["prepared_by"] != report["commands"][side]:
                raise ValueError("index prepared by another executable")
    if "pairs" not in report:
        if historical or not responses:
            raise ValueError("incomplete run")
        for row in responses.values():
            quality(row, corpus, judgments)
            latency(row, len(judgments))
        return
    pairs = report["pairs"]
    tools = report["summary"].keys()
    if not tools or len(pairs) < 2 or len(pairs) % 2:
        raise ValueError("incomplete paired run")
    for side in "ab":
        results = responses[side] if historical else responses
        if results.keys() != tools:
            raise ValueError("inconsistent tool set")
        for row in results.values():
            quality(row, corpus, judgments)
        for pair in pairs:
            if pair[side].keys() != tools:
                raise ValueError("missing timed tool")
            for row in pair[side].values():
                latency(row, len(judgments))
    for tool in tools:
        for metric in ("first_ms", "p50", "p95", "total_ms"):
            summary = report["summary"][tool][metric]
            a = [pair["a"][tool][metric] for pair in pairs]
            b = [pair["b"][tool][metric] for pair in pairs]
            check(summary, "a", statistics.median(a))
            check(summary, "b", statistics.median(b))
            if historical:
                if summary.keys() != {"a", "b"}:
                    raise ValueError("different policies cannot claim exact speedup")
            else:
                ratios = [x / y for x, y in zip(a, b, strict=True)]
                check(summary, "median_speedup", statistics.median(ratios))
                check(summary, "wins", sum(r > 1 for r in ratios))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    dataset = json.loads(args.reports[0].read_text())["collection"]
    corpus, _, judgments = read_archive(args.archive, dataset)
    for path in args.reports:
        report = json.loads(path.read_text())
        if (
            report["dataset"] != DATASETS[dataset][0]
            or report["collection"] != dataset
            or report["docs"] != len(corpus)
        ):
            raise ValueError(f"{path} does not match the archive")
        verify(report, corpus, judgments)
        print(f"Verified {path.name} on all {len(judgments)} judged queries")


if __name__ == "__main__":
    main()
