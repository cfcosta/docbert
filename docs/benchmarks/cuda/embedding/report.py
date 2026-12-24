"""Recompute the release CSV from per-call samples. Requires both pinned BEIR ZIPs."""

import argparse
import csv
import itertools
import math
import runpy
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENCODER = HERE.parent / "encoder"
RELEASE = HERE.parents[1] / "release"
SCRIPTS = HERE.parents[3] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from bench_fixture import read_report
from latency import percentiles_ms
from scifact import read_archive
from transfer import verify as check_transfers

check_mcp = runpy.run_path(str(SCRIPTS / "check-mcp-results.py"))["verify"]
query_summary = runpy.run_path(str(ENCODER / "measure.py"))["summarize"]
documents = runpy.run_path(str(ENCODER / "verify_documents.py"))
shapes = read_report(ENCODER / "shapes.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_pairs(pairs):
    require(len(pairs) >= 2 and len(pairs) % 2 == 0, "incomplete pairs")
    for i, pair in enumerate(pairs):
        require("".join(pair) == ("ab", "ba")[i % 2], "incorrect process order")


def check_score_errors(data, prior):
    """Recompute exact order statistics from the frequencies, without PyTorch."""
    require(all(data[k] == v for k, v in prior.items()), "changed score check")
    for name in ("cpu_cuda", "shortlist_full_cuda"):
        stats = data["absolute_errors"][name]
        values, counts = zip(*stats["frequencies"], strict=True)
        require(
            list(values) == sorted(set(values))
            and 0 <= values[0] <= values[-1] <= 1e-4
            and all(type(n) is int and n > 0 for n in counts),
            "invalid error frequencies",
        )
        cumulative = list(itertools.accumulate(counts))
        n = cumulative[-1]
        require(n == stats["samples"] and n <= data["scores"], "score count")
        if name == "cpu_cuda":
            require(n == data["scores"], "missing scores")
        else:
            require(n == 80 * data["queries"], "missing shared scores")

        def at(i, values=values, cumulative=cumulative):
            return next(v for v, end in zip(values, cumulative, strict=True) if end > i)

        require(
            stats["p50"] == (at((n - 1) // 2) + at(n // 2)) / 2
            and stats["p99"] == at(math.ceil(0.99 * n) - 1)
            and stats["p100"] == values[-1] == data["max_abs_" + name],
            "score error percentiles",
        )


def check_binaries(path, data, builds):
    """Match the recorded arms with their source builds, if a manifest is supplied."""
    if not builds:
        return
    cargo, nix = builds["cargo"], builds["nix"]
    packed = nix["packed"]["binary_sha256"]
    if path.parent.name == "encoder":
        expected = cargo["packed"]["query_replay"]
        observed = data["executable"]
    elif path.parent.name == "mcp":
        require(data["prepared_by"] == cargo["baseline"]["docbert"], "index builder")
        expected = dict.fromkeys("ab", packed)
        observed = (
            data["commands"]
            if "pairs" in data
            else dict.fromkeys("ab", data["command"])
        )
    elif path.name.startswith("batch"):
        if data["mode"] == "documents":
            a, b = (cargo[k]["encode_speed"] for k in ("baseline", "packed"))
        else:
            a, b = (cargo[k]["index_speed"] for k in ("graph", "packed"))
        expected = {"a": a, "b": a if "control" in path.name else b}
        observed = data["binaries"]
    else:
        a, b = nix["graph"]["binary_sha256"], packed
        if "smoke" in path.name:
            a, b = (cargo[k]["docbert"] for k in ("graph", "packed"))
        expected = {"a": a, "b": a if "control" in path.name else b}
        observed = data["commands"]
    require(observed == expected, f"unexpected executable in {path.name}")


def check_ratio(pairs, summary):
    ratios = [p["a"] / p["b"] for p in pairs]
    require(summary["wins"] == sum(x > 1 for x in ratios), "win count")
    require(
        math.isclose(
            summary["median_speedup"], statistics.median(ratios), rel_tol=1e-12
        ),
        "paired ratio",
    )


def index_samples(report, digests=documents["DUMPS"]):
    """Check the per-repeat observations, process medians and paired totals."""
    pairs = report["pairs"]
    raw = [pair.copy() for pair in report["samples_ms"]]
    check_pairs(pairs)
    check_pairs(raw)
    runtime = report["runtime"]
    require(
        len(pairs) == len(raw)
        and report["mode"] in ("documents", "index")
        and runtime["batch_size"] in digests
        and runtime["dtype"] == "bf16"
        and runtime["docs"] == 128
        and "cuda" in runtime["device"].lower(),
        "wrong sample or workload",
    )
    repeats = runtime["repeats"]
    require(
        report["args"]
        == [
            "--model",
            documents["MODEL"],
            "--docs",
            "128",
            "--batch-size",
            str(runtime["batch_size"]),
            "--repeats",
            str(repeats),
        ]
        and len(bytes.fromhex(report["dump_sha256"])) == 32,
        "different batch settings or missing output",
    )
    if report["mode"] == "documents":
        require(
            report["dump_sha256"] == digests[runtime["batch_size"]]
            # Keep the historical check. New reports count actual pairs
            # separately for each binary.
            and (
                "parallel_batches" not in runtime
                if "document_pairs" in report
                else runtime["parallel_batches"] is False
            )
            and not runtime["uniform"]
            and runtime["total_valid_tokens"] == 17205,
            "changed document embeddings",
        )
    else:
        require(runtime["submission_batch"] == 128, "wrong submission size")
        if runtime["batch_size"] == 64:
            reference = read_report(HERE.parent / "qkv-index.json")
            require(
                report["dump_sha256"] == reference["dump_sha256"]
                and report["args"][:-1] == reference["args"][:-1]
                and runtime == {**reference["runtime"], "repeats": repeats},
                "different batch 64 index snapshot",
            )
    metrics = list(report["summary"])
    for pair, samples in zip(pairs, raw, strict=True):
        for side in "ab":
            row = samples[side]
            if report["mode"] == "documents":
                require(repeats == runtime["checked_samples"], "unchecked outputs")
                row = {"wall_ms": row}
            else:
                for a, b, total in zip(
                    row["wall_ms"], row["plaid_ms"], row["total_ms"], strict=True
                ):
                    require(math.isclose(a + b, total, rel_tol=1e-12), "stage total")
            require(set(row) == set(metrics), "stage coverage")
            samples[side] = row
            for k in metrics:
                require(
                    len(row[k]) == repeats
                    and statistics.median(row[k]) == pair[side][k],
                    "process median",
                )
    for metric in metrics:
        by_stage = [{s: p[s][metric] for s in "ab"} for p in pairs]
        check_ratio(by_stage, report["summary"][metric])
        for s in "ab":
            require(
                report["summary"][metric][s]
                == statistics.median(p[s] for p in by_stage),
                "median of process medians",
            )
            dist = percentiles_ms(t for p in raw for t in p[s][metric])
            recorded = report["latency"]
            if report["mode"] == "index":
                recorded = recorded[metric]
            require(recorded[s] == dist, "pooled index timings")
            yield metric, s, dist


def sync_samples(report, expected, details, *, packed_control=False):
    pairs = report["pairs"]
    check_pairs(pairs)
    results = report["outputs"]
    require(results["index"] == expected["index"], "different PLAID file")
    if expected["collection"] == "scifact":
        unfused = read_report(RELEASE / "checks/unfused.json")
        reference = unfused["fresh_scifact"][expected["dtype"]]
        for table, name in (
            ("embedding", "embeddings"),
            ("config", "doc_chunks"),
            ("config", "chunk_owners"),
        ):
            require(
                results[table][name]
                == {k: reference[name][k] for k in ("sha256", "count")},
                f"different {name} from the unfused reference",
            )
        require(results["index"] == reference["plaid"]["sha256"], "unfused index")
    require(
        results["embedding"]["embeddings"]["count"] == expected["layout"]["chunks"],
        "missing embeddings",
    )
    require(
        results["config"]["document_metadata"]["count"] == expected["docs"],
        "missing documents",
    )
    require(
        all(
            report[k] == expected[k]
            for k in ("dtype", "model", "model_id", "model_files", "dataset")
        ),
        "sync fixture",
    )
    if "transfer" in report:
        require(
            (report["commands"]["a"] == report["commands"]["b"]) == packed_control
            and report["transfer"]
            == {
                "submissions": math.ceil(details["chunks"] / details["submission"]),
                "dense_bytes": details["dense_bytes"],
                "selected_bytes": details["packed_bytes"],
                "flag_bytes": 4 * math.ceil(details["chunks"] / details["submission"]),
                "plan_bytes": 8 * details["chunks"],
            },
            "unexpected packed transfer coverage",
        )
    else:
        require(
            not packed_control and report["commands"]["a"] == report["commands"]["b"],
            "unverified candidate transfer",
        )
    summary = report["summary"]
    check_ratio(pairs, summary)
    for s in "ab":
        dist = percentiles_ms(p[s] * 1000 for p in pairs)
        require(
            dist == summary["latency"][s]
            and statistics.median(p[s] for p in pairs) == summary[s + "_seconds"],
            "sync timings",
        )
        yield "sync", s, dist


def mcp_samples(report, reference, corpus, judgments, lengths):
    check_mcp(report, corpus, judgments)
    for k in (
        "collection",
        "dataset",
        "docs",
        "dtype",
        "model_id",
        "model",
        "model_files",
        "index",
        "layout",
    ):
        require(report[k] == reference[k], f"changed MCP {k}")
    mode = report.get("mode", report.get("modes", {}).get("b"))
    require(
        report["device"] == "cuda"
        and report.get("auto_cache_mib", 512) == 512
        and set(report["responses"]) == {"semantic_search", "search"}
        and ("pairs" not in report or report["modes"] == dict.fromkeys("ab", "auto")),
        "wrong MCP workload",
    )
    if "query_graph" in report:
        dispatch = report["query_graph"]
        if "pairs" in report:
            dispatch = dispatch["b"]
        # Both tools repeat the first five sorted judgments as warmups.
        bypasses = (lengths[:5] + lengths).count(48) * len(report["responses"])
        require(dispatch["bypasses"] == bypasses, "unexpected graph bypasses")
    old = reference["responses"]["b"]
    if mode != "auto":
        suffix = {"stream": "exhaustive", "shortlist": "shortlist"}[mode]
        forced = read_report(RELEASE / f"{report['collection']}-bf16-{suffix}.json.gz")
        require(forced["index"] == report["index"], "different forced index")
        old = forced["responses"]
    for tool, row in report["responses"].items():
        require(
            all(row[k] == old[tool][k] for k in ("digest", "ranked")),
            "different release answers",
        )
    if "pairs" not in report:
        for tool, row in report["responses"].items():
            retained = row["memory"]["retained_index_bytes"]
            bound = report["layout"]["cache_bound_bytes"]
            require(
                0 <= retained <= bound
                and (retained > 0) == (mode == "auto" and bound <= 512 << 20),
                "unexpected retained index",
            )
            yield tool, "single", row["latency"]
        return
    pairs = report["pairs"]
    check_pairs(pairs)
    for tool, summary in report["summary"].items():
        for s in "ab":
            yield tool, s, summary["latency"][s]
            yield (
                tool + " first",
                s,
                percentiles_ms(p[s][tool]["first_ms"] for p in pairs),
            )
            if report["collection"] == "scidocs" and tool == "search":
                # Track the same input across processes and repeats, even if
                # another query becomes the slowest. It remains in the pool.
                key = "53115fffaa36c99a45fb7741fa74d66aa4fb8517"
                i = sorted(judgments).index(key)
                values = (p[s][tool]["elapsed_ns"][i] for p in pairs)
                yield f"{tool} {key}", s, percentiles_ms(values, ns=True)


def check_package(root, builds):
    checks = root / "checks"
    installed = builds["nix"]["packed"]["binary_sha256"]
    cpu = read_report(checks / "cpu-policy.json")
    prior = read_report(RELEASE / "checks/cpu-policy.json")
    require(
        cpu.pop("executable") == builds["nix"]["cpu"]["binary_sha256"]
        and cpu["cuda_shortlist"].pop("executable") == installed,
        "wrong CPU policy binaries",
    )
    prior.pop("executable")
    prior["cuda_shortlist"].pop("executable")
    require(cpu == prior, "CPU policy changed")

    cargo = read_report(checks / "reload.json")
    nix = read_report(checks / "reload-installed.json")
    prior = read_report(RELEASE / "checks/reload.json")
    prior.pop("binary_sha256")
    require(
        cargo.pop("binary_sha256") == builds["cargo"]["packed"]["docbert"]
        and nix.pop("binary_sha256") == installed
        and cargo == nix
        and nix.pop("window") == 8
        and nix.pop("query_graph") == {"launches": 2392, "bypasses": 8}
        and nix == prior,
        "different live replacement results",
    )
    boundaries = read_report(checks / "cache-boundaries.json")
    for dataset in shapes:
        auto = read_report(root / f"mcp/{dataset}-memory.json.gz")
        bound = auto["layout"]["cache_bound_bytes"]
        for budget in (math.ceil(bound / 2**20) - 1, math.ceil(bound / 2**20)):
            case = boundaries[f"{dataset}-{budget}"]
            fits = bound <= budget << 20
            name = (
                "memory"
                if fits == (bound <= 512 << 20)
                else ("stream" if fits else "shortlist")
            )
            expected_file = f"{dataset}-{name}.json.gz"
            ref = read_report(root / "mcp" / expected_file)
            require(
                case["cache_mib"] == budget
                and case["compared_to"] == expected_file
                and case["cache_bound_bytes"] == bound
                and case["binary_sha256"] == installed
                and case["index"] == ref["index"] == auto["index"]
                and case["graph"] == ref["query_graph"],
                "wrong boundary coverage",
            )
            for tool, expected in ref["responses"].items():
                row = case["responses"][tool]
                require(
                    row["digest"] == expected["digest"]
                    and fits == (row["memory"]["retained_index_bytes"] > 0),
                    "wrong policy at the cache boundary",
                )


def recordings(root, archives):
    builds = (
        read_report(root / "builds.json") if (root / "builds.json").exists() else None
    )
    if builds:
        check_package(root, builds)
    stores = root / "checks/fixtures.json"
    fixtures = read_report(stores) if stores.exists() else {}
    reference_path = root / "checks/reference.json"
    oracle = read_report(reference_path) if reference_path.exists() else {}
    dual = root / "checks/dual.json"
    if dual.exists():
        order = itertools.product((1, 2), (16, 64))
        for (repeat, batch), test in zip(order, read_report(dual), strict=True):
            pairs = test["reference_fused_ms"]
            require(
                (test["repeat"], test["batch"]) == (repeat, batch)
                and test["differences"] == 0
                and len(pairs) == 40,
                "dual projection coverage",
            )
            for arm, times in zip("ab", zip(*pairs, strict=True), strict=True):
                yield dual, f"batch {batch} run {repeat}", arm, percentiles_ms(times)
    for dataset, details in shapes.items():
        release = read_report(RELEASE / f"{dataset}-bf16-history.json.gz")
        original = read_report(ENCODER / f"{dataset}-graph.json.gz")
        if oracle:
            reference = oracle[dataset]
            tokens = sum(original["lengths"])
            require(
                reference["cuda_bf16_sha256"] == original["dump_sha256"]
                and reference["queries"] == len(original["lengths"])
                and reference["component_absolute_error"]["samples"] == 128 * tokens
                and reference["token_cosine_distance"]["samples"] == tokens,
                "different vectors or incomplete CPU reference",
            )
        scores = root / "checks" / f"{dataset}-scores.json"
        if scores.exists():
            prior = RELEASE / f"checks/{dataset}-bf16-scores.json"
            data = read_report(scores)
            check_score_errors(data, read_report(prior))
            exports = data["matching_exports"]
            require(
                data["query_sha256"] == original["dump_sha256"]
                and exports["bytes"] > 0
                and len(bytes.fromhex(exports["sha256"])) == 32,
                "unexpected score export or query vectors",
            )
            if builds:
                require(
                    exports["eager"] == builds["cargo"]["baseline"]["mcp_scores"]
                    and exports["graph_requested"]
                    == builds["cargo"]["packed"]["mcp_scores"],
                    "wrong scoring executables",
                )
        corpus, _, judgments = read_archive(archives / f"{dataset}.zip", dataset)
        for path in sorted((root / "encoder").glob(dataset + "-*.json.gz")):
            r = read_report(path)
            check_binaries(path, r, builds)
            require(
                r["dataset"] == dataset
                and r["control"] == ("control" in path.name)
                and r["lengths"] == original["lengths"]
                and r["dump_sha256"] == original["dump_sha256"],
                "changed query embeddings",
            )
            summary = query_summary(r)
            require(r["summary"] == summary, "incorrect query summary")
            for s in "ab":
                for k in ("initial", "warm"):
                    yield path, "encoder " + k, s, summary[k]["latency"][s]
                yield path, "encoder first", s, summary["initial"]["first_calls"][s]
        for path in sorted((root / "mcp").glob(dataset + "-*.json.gz")):
            r = read_report(path)
            check_binaries(path, r, builds)
            require(
                ("query_graph" in r)
                == (not any(k in path.name for k in ("stock", "control"))),
                "wrong graph setting",
            )
            for metric, arm, stats in mcp_samples(
                r, release, corpus, judgments, original["lengths"]
            ):
                yield path, metric, arm, stats
        hashes = None
        outputs = {}
        for path in sorted((root / "index").glob(dataset + "-*.json.gz")):
            r = read_report(path)
            if "transfer" in path.name:
                summary, digests = check_transfers(r, details)
                require(
                    ("direct_ns" in summary) == ("-direct" in path.name),
                    "missing or unexpected direct transfer comparison",
                )
                require(
                    hashes is None or hashes == digests,
                    "changed Ward inputs across runs",
                )
                hashes = digests
                for label, metric in (
                    ("control_ns", "dense vs dense"),
                    ("packed_ns", "dense vs packed"),
                    ("direct_ns", "direct vs packed"),
                ):
                    if label in summary:
                        for s in "ab":
                            yield path, metric, s, summary[label]["latency"][s]
            else:
                check_binaries(path, r, builds)
                expected = release
                if "-f32-" in path.name:
                    expected = read_report(RELEASE / f"{dataset}-f32-resident.json.gz")
                for metric, arm, stats in sync_samples(r, expected, details):
                    yield path, metric, arm, stats
                if fixtures:
                    fixture = fixtures[f"{dataset}-{r['dtype']}"]
                    require(
                        fixture["outputs"] == r["outputs"],
                        "fresh sync differs from the original prepared store",
                    )
                    if builds:
                        builder = (
                            builds["nix"]["graph"]["binary_sha256"]
                            if r["dtype"] == "f32"
                            else builds["cargo"]["baseline"]["docbert"]
                        )
                        require(
                            fixture["prepared_by"] == builder, "wrong store builder"
                        )
                require(
                    outputs.setdefault(r["dtype"], r["outputs"]) == r["outputs"],
                    "different logical LMDB or index contents",
                )
    dumps = {}
    for path in sorted((root / "index").glob("batch*.json.gz")):
        r = read_report(path)
        stage = (
            "documents"
            if r["mode"] == "documents"
            else ("control" if r["binaries"]["a"] == r["binaries"]["b"] else "index")
        )
        require(
            path.name == f"batch{r['runtime']['batch_size']}-{stage}.json.gz",
            "unexpected batch label",
        )
        check_binaries(path, r, builds)
        key = r["mode"], tuple(r["args"])
        require(
            dumps.setdefault(key, r["dump_sha256"]) == r["dump_sha256"], "batch outputs"
        )
        for metric, arm, stats in index_samples(r):
            yield path, metric, arm, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(
        ["source", "measurement", "arm", "samples", "p50_ms", "p99_ms", "p100_ms"]
    )
    rows = list(recordings(args.root, args.archives))
    require(rows, "no recordings")
    for path, metric, arm, stats in rows:
        output.writerow(
            [
                path.relative_to(args.root),
                metric,
                arm,
                stats["samples"],
                *(f"{stats[p + '_ms']:.6f}" for p in ["p50", "p99", "p100"]),
            ]
        )


if __name__ == "__main__":
    main()
