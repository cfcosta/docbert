"""Recompute published MCP quality and latency from --samples and BEIR.

Run with the original archive and one or more JSON or JSON.gz reports
for that corpus. Use --csv to export process medians and pooled latency.
No model, DocBERT executable or GPU is needed. Replaying the benchmark
is still required to validate the full response digests and dispatch.
"""

import argparse
import csv
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

from bench_fixture import read_report
from latency import percentiles_ms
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
    if "latency" in row and row["latency"] != percentiles_ms(ns, ns=True):
        raise ValueError("invalid single-run latency distribution")


def pooled(report, tool, side):
    return percentiles_ms(
        (t for pair in report["pairs"] for t in pair[side][tool]["elapsed_ns"]),
        ns=True,
    )


def verify(report, corpus, judgments):
    historical = "baseline" in report
    responses = report["responses"]
    if "query_graph" in report:
        graph = report["query_graph"]
        if "pairs" in report:
            baseline = graph.get("a")
            graph = graph["b"]
            if baseline != {"launches": 0, "bypasses": 0} and (
                historical or baseline != graph
            ):
                raise ValueError("inconsistent query graph baseline")
        tools = responses["b"] if historical else responses
        expected = len(tools) * (len(judgments) + 5)
        if (
            report.get("dtype") != "bf16"
            or any(type(graph[k]) is not int for k in ("launches", "bypasses"))
            or graph["launches"] <= 0
            or graph["bypasses"] < 0
            or graph["launches"] + graph["bypasses"] != expected
        ):
            raise ValueError("inconsistent query graph coverage")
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
    elif report.get("modes", {}).get("a") == "original" and (
        "pairs" not in report
        or report["modes"]["b"] != "shortlist"
        or report["prepared_by"] != report["commands"]["a"]
    ):
        raise ValueError("expected a paired shortlist replay on the original index")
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
        recorded = report["summary"][tool]
        if "latency" in recorded and recorded["latency"] != {
            side: pooled(report, tool, side) for side in "ab"
        }:
            raise ValueError("invalid pooled latency distribution")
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


def release_rows(name, report):
    """One row per tool and arm, with ratios only for identical responses."""
    paired = "pairs" in report
    historical = "baseline" in report
    for side in "ab" if paired else [""]:
        fixture = report["baseline"] if historical and side == "a" else report
        answers = report["responses"]
        if historical:
            answers = answers[side]
        for tool, result in answers.items():
            times = report["summary"][tool] if paired else {}
            comparison = {}
            if side == "b" and not historical:
                comparison = times["p50"]
            mode = report["modes"][side] if paired else report["mode"]
            budget = {"auto": report.get("auto_cache_mib", 512), "stream": 0}
            distribution = (
                pooled(report, tool, side)
                if paired
                else percentiles_ms(result["elapsed_ns"], ns=True)
            )
            yield {
                "report": name,
                "dataset": fixture["collection"],
                "dtype": fixture["dtype"],
                "tool": tool,
                "arm": side,
                "mode": mode,
                "cache_mib": budget.get(mode),
                "processes": len(report["pairs"]) if paired else 1,
                "queries_per_process": result["queries"],
                "hits_per_process": result["hits"],
                "recall10": result["recall10"],
                "ndcg10": result["ndcg10"],
                "first_ms": times["first_ms"][side] if paired else result["first_ms"],
                "p50_ms": times["p50"][side] if paired else result["p50"],
                "p95_ms": times["p95"][side] if paired else result["p95"],
                "total_ms": times["total_ms"][side] if paired else result["total_ms"],
                "paired_p50_a_over_b": comparison.get("median_speedup"),
                "p50_wins_b": comparison.get("wins"),
                **{f"pooled_{key}": value for key, value in distribution.items()},
                "index_sha256": fixture["index"],
                "binary_sha256": report["commands"][side]
                if paired
                else report["command"],
                "response_sha256": result["digest"],
            }


def scoring(report, mode):
    if mode == "auto":
        size = report["layout"]["cache_bound_bytes"]
        budget = report.get("auto_cache_mib", 512) << 20
        return "exhaustive" if 0 < size <= budget else "shortlist"
    if mode == "stream":
        return "exhaustive"
    return mode


class Release:
    """Check the recorded builds and agreement across independent reports."""

    def __init__(self, builds):
        self.binaries = {k: v["binary_sha256"] for k, v in builds["packages"].items()}
        self.tools = set(builds["replay"]["tools"])
        self.limit = builds["replay"]["limit"]
        self.model = builds["model"]
        self.budget = builds["replay"]["cache_mib"]
        self.comparisons = builds["comparisons"]
        self.fixtures = {}
        self.results = {}

    def plan(self, name, report):
        if report["device"] != "cuda" or any(
            report.get(k) != v for k, v in self.model.items()
        ):
            raise ValueError(f"{name}: expected the same default CUDA model")
        label = name.removesuffix(".gz").removesuffix(".json")
        prefix = f"{report['collection']}-{report['dtype']}-"
        plan = self.comparisons.get(label.removeprefix(prefix))
        if not label.startswith(prefix) or not plan:
            raise ValueError(f"{name}: unknown collection, precision or experiment")
        historical = plan.get("fresh", False)
        if historical != ("baseline" in report):
            raise ValueError(f"{name}: unexpected historical comparison")
        if report.get("auto_cache_mib", 512) != plan.get("cache_mib", self.budget):
            raise ValueError(f"{name}: unexpected cache budget")
        old_index = plan.get("a") == "original" and not historical
        builder = "history" if old_index else "candidate"
        if report["prepared_by"] != self.binaries[builder]:
            raise ValueError(f"{name}: unexpected indexing executable")
        candidate = self.binaries["candidate"]
        if ("pairs" in report) != ("baseline" in plan):
            raise ValueError(f"{name}: wrong number of arms")
        if "pairs" in report:
            expected = {"a": self.binaries[plan["baseline"]], "b": candidate}
            if report["commands"] != expected:
                raise ValueError(f"{name}: unexpected pair of executables")
            for i, pair in enumerate(report["pairs"]):
                if list(pair) != list("ba" if i % 2 else "ab"):
                    raise ValueError(f"{name}: expected alternating AB and BA")
            modes = report["modes"]
        else:
            if report["command"] != candidate:
                raise ValueError(f"{name}: unexpected replay executable")
            modes = {"b": report["mode"]}
        if modes != {k: plan[k] for k in "ab" if k in plan}:
            raise ValueError(f"{name}: wrong search modes")
        return plan, modes

    def check(self, name, report):
        plan, modes = self.plan(name, report)
        historical = "baseline" in report
        for side, mode in modes.items():
            fixture = report["baseline"] if historical and side == "a" else report
            layout = fixture["layout"]
            bound = 4 * layout["tokens"] * layout["dim"] + 8 * layout["chunks"]
            if layout["cache_bound_bytes"] != bound or bound <= 0:
                raise ValueError(f"{name}: incorrect cache bound")
            # A rebuild that keeps old embeddings has its own input data.
            source = plan.get("source", "candidate")
            if fixture["prepared_by"] == self.binaries["history"]:
                source = "history"
            data = report["collection"], report["dtype"], source
            index = fixture["index"], layout
            if self.fixtures.setdefault(data, index) != index:
                raise ValueError(f"{name}: changed {source} index")
            answers = report["responses"][side] if historical else report["responses"]
            if answers.keys() != self.tools:
                raise ValueError(f"{name}: expected all release tools")
            policy = "shortlist" if mode == "original" else scoring(report, mode)
            for tool, row in answers.items():
                if row["hits"] != self.limit * row["queries"] or not re.fullmatch(
                    "[0-9a-f]{64}", row["digest"]
                ):
                    raise ValueError(f"{name}: invalid result count or digest")
                key = report["dtype"], fixture["index"], policy, tool
                result = row["digest"], row["ranked"]
                if self.results.setdefault(key, result) != result:
                    raise ValueError(
                        f"{name}: inconsistent {tool} results for {policy}"
                    )


def policy_delta(shortlist, exhaustive, judgments):
    """Compare two verified replays of the same index, one query at a time."""
    for key in (
        "dataset",
        "model",
        "model_files",
        "dtype",
        "device",
        "index",
        "layout",
    ):
        if shortlist[key] != exhaustive[key]:
            raise ValueError(f"policy comparison changed {key}")
    if shortlist.get("model_id") != exhaustive.get("model_id"):
        raise ValueError("policy comparison changed model_id")

    def command(report, expected):
        if "baseline" in report or report["device"] != "cuda":
            raise ValueError("expected a CUDA replay")
        if "pairs" in report:
            mode, exe = report["modes"]["b"], report["commands"]["b"]
        else:
            mode, exe = report["mode"], report["command"]
        if scoring(report, mode) != expected:
            raise ValueError("expected shortlist then exhaustive scoring")
        return exe

    if command(shortlist, "shortlist") != command(exhaustive, "exhaustive"):
        raise ValueError("policy comparison changed executable")
    if shortlist["responses"].keys() != exhaustive["responses"].keys():
        raise ValueError("policy comparison changed tools")
    # Retain exact recall fractions through resampling. Rounding individual
    # queries first can change the last digit of a published percentage.
    positives = {k: set(judgments[k]) for k in sorted(judgments)}
    scale = math.lcm(*(len(docs) for docs in positives.values()))
    n = len(positives)
    denominator = n * scale
    output = {}
    for tool, first in shortlist["responses"].items():
        second = exhaustive["responses"][tool]
        deltas = []
        for key, relevant in positives.items():
            a = len(relevant.intersection(first["ranked"][key]))
            b = len(relevant.intersection(second["ranked"][key]))
            deltas.append((b - a) * (scale // len(relevant)))
        # Resample paired query differences. Repeated process timings
        # are never additional observations about retrieval quality.
        rng = random.Random(20261222)
        bootstrap = sorted(sum(rng.choices(deltas, k=n)) for _ in range(10_000))
        output[tool] = {
            "recall10_delta": sum(deltas) / denominator,
            "recall10_bootstrap95": [bootstrap[i] / denominator for i in (249, 9749)],
            "improved": sum(d > 0 for d in deltas),
            "unchanged": deltas.count(0),
            "worse": sum(d < 0 for d in deltas),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--compare-policies",
        action="store_true",
        help="give shortlist and exhaustive replays in order to compare Recall@10",
    )
    output.add_argument(
        "--csv", action="store_true", help="export verified release numbers"
    )
    parser.add_argument(
        "--builds",
        type=Path,
        help="cross-check the published reports against builds.json",
    )
    parser.add_argument("archive", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    if args.compare_policies and len(args.reports) != 2:
        parser.error("provide a shortlist and an exhaustive report")
    dataset = read_report(args.reports[0])["collection"]
    corpus, _, judgments = read_archive(args.archive, dataset)
    release = Release(read_report(args.builds)) if args.builds else None
    policies = []
    rows = []
    for path in args.reports:
        report = read_report(path)
        if (
            report["dataset"] != DATASETS[dataset][0]
            or report["collection"] != dataset
            or report["docs"] != len(corpus)
        ):
            raise ValueError(f"{path} does not match the archive")
        verify(report, corpus, judgments)
        if release:
            release.check(path.name, report)
        print(
            f"Verified {path.name} on all {len(judgments)} judged queries",
            file=sys.stderr,
        )
        if args.compare_policies:
            policies.append(report)
        if args.csv:
            rows.extend(release_rows(path.name, report))
    if args.compare_policies:
        print(json.dumps(policy_delta(*policies, judgments), indent=2))
    if args.csv:
        writer = csv.DictWriter(
            sys.stdout, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
