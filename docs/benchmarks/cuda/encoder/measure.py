"""Compare automatic GTE BF16 replay with a separate pre-replay build."""

import argparse
import gzip
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
from latency import percentiles_ms
from scifact import DATASETS, read_archive

MODEL = json.loads((ROOT / "docs/benchmarks/release/builds.json").read_text())["model"]
PREFIXES = "scifact-prefixes"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stats(times):
    ordered = sorted(times)
    return {
        "first_ms": times[0] / 1e6,
        "p50_ms": statistics.median(times) / 1e6,
        "p95_ms": ordered[len(times) * 95 // 100] / 1e6,
        "total_ms": sum(times) / 1e6,
    }


def summarize(report):
    dataset = report["dataset"]
    if dataset == PREFIXES:
        digest, n, _, _ = DATASETS["scifact"]
    else:
        digest, _, n, _ = DATASETS[dataset]
    if (report["archive"], report["model"]) != (digest, MODEL["model"]):
        raise ValueError("unexpected fixture")
    lengths = report["lengths"]
    if len(lengths) != n or not all(1 <= x <= 48 for x in lengths):
        raise ValueError("invalid query lengths")
    if dataset == PREFIXES and lengths.count(48) < n * 0.95:
        raise ValueError("expected full-width queries in the paper prefix check")
    if "executables" in report:
        a, b = (report["executables"][s] for s in "ab")
        if (a == b) != report["control"]:
            raise ValueError("invalid build identities")
    pairs = report["pairs"]
    if len(pairs) < 2 or len(pairs) % 2:
        raise ValueError("need an even number of pairs")
    for i, pair in enumerate(pairs):
        if "".join(pair) != ("ab", "ba")[i % 2]:
            raise ValueError("incorrect process order")
        for side, run in pair.items():
            if "executables" in report:
                if run["graph"] != (side == "b" or report["control"]):
                    raise ValueError("unexpected automatic dispatch")
                expected = 2 * n if run["graph"] else 0
                if run["launches"] != expected:
                    raise ValueError("unexpected number of launches")
            elif run["graph"] != (side == "b" and not report["control"]):
                raise ValueError("unexpected historical dispatch")
            if run["sha256"] != report["dump_sha256"]:
                raise ValueError("changed output")
            if len(run["ns"]) != 2 or any(
                len(ts) != n or any(type(x) is not int or x <= 0 for x in ts)
                for ts in run["ns"]
            ):
                raise ValueError("missing or invalid sample")
    summary = {}
    for pass_id, name in enumerate(("initial", "warm")):
        a, b = ([stats(p[side]["ns"][pass_id]) for p in pairs] for side in "ab")
        summary[name] = {}
        for metric in a[0]:
            x, y = ([row[metric] for row in arm] for arm in (a, b))
            ratios = [u / v for u, v in zip(x, y, strict=True)]
            summary[name][metric] = {
                "a": statistics.median(x),
                "b": statistics.median(y),
                "median_speedup": statistics.median(ratios),
                "wins": sum(r > 1 for r in ratios),
            }
        # A median of process maxima would hide the slowest request.
        summary[name]["latency"] = {
            side: percentiles_ms(
                (t for pair in pairs for t in pair[side]["ns"][pass_id]), ns=True
            )
            for side in "ab"
        }
        summary[name]["p99_wins"] = sum(
            percentiles_ms(pair["a"]["ns"][pass_id], ns=True)["p99_ms"]
            > percentiles_ms(pair["b"]["ns"][pass_id], ns=True)["p99_ms"]
            for pair in pairs
        )
    summary["initial"]["first_calls"] = {
        side: percentiles_ms((pair[side]["ns"][0][0] for pair in pairs), ns=True)
        for side in "ab"
    }
    return summary


def sustained_lead(pair):
    """First prefix after which the graph stays ahead through the last query."""
    a, b = (pair[side]["ns"][0] for side in "ab")
    saved = last_behind = 0
    for i, (stock, replay) in enumerate(zip(a, b, strict=True), 1):
        saved += stock - replay
        if saved <= 0:
            last_behind = i
    return last_behind + 1 if last_behind < len(a) else None


def measure(args):
    if args.pairs < 2 or args.pairs % 2:
        raise ValueError("need an even number of pairs")
    for name, expected in MODEL["model_files"].items():
        if sha256(args.model / name) != expected:
            raise ValueError(f"unexpected {name}")
    dataset = "scifact" if args.dataset == PREFIXES else args.dataset
    corpus, queries, judgments = read_archive(args.archive, dataset)
    # Exercise the 48-token limit with real text. Keep this workload
    # separate from judged queries and never use it to report recall.
    if args.dataset == PREFIXES:
        texts = [corpus[k][:640] for k in sorted(corpus)]
    else:
        texts = [queries[k] for k in sorted(judgments)]
    builds = {"a": args.baseline or args.binary, "b": args.binary}
    executables = {key: sha256(exe) for key, exe in builds.items()}
    report = {
        "dataset": args.dataset,
        "archive": DATASETS[dataset][0],
        "model": MODEL["model"],
        "executables": executables,
        "control": executables["a"] == executables["b"],
        "pairs": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        path, dump = Path(tmp) / "texts.json", Path(tmp) / "out.bin"
        path.write_text(json.dumps(texts))
        for i in range(args.pairs):
            pair = {}
            for side in ("ab", "ba")[i % 2]:
                graph = side == "b" or report["control"]
                run = json.loads(
                    subprocess.check_output([builds[side], args.model, path, dump])
                )
                lengths = run.pop("lengths")
                if report.setdefault("lengths", lengths) != lengths:
                    raise ValueError("changed lengths")
                if dump.stat().st_size != 4 * (len(texts) + 128 * sum(lengths)):
                    raise ValueError("incorrect output size")
                run["sha256"] = sha256(dump)
                dump.unlink()
                if (
                    run["graph"] != graph
                    or report.setdefault("dump_sha256", run["sha256"]) != run["sha256"]
                ):
                    raise ValueError(f"dispatch or output mismatch in pair {i + 1}")
                pair[side] = run
            report["pairs"].append(pair)
            print(
                args.dataset,
                i + 1,
                {s: percentiles_ms(r["ns"][1], ns=True) for s, r in pair.items()},
                file=sys.stderr,
                flush=True,
            )
    report["summary"] = summarize(report)
    args.out.write_bytes(
        gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0)
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run")
    run.add_argument("binary", type=Path)
    run.add_argument("model", type=Path)
    run.add_argument("dataset", choices=[*DATASETS, PREFIXES])
    run.add_argument("archive", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--pairs", type=int, default=12)
    run.add_argument(
        "--baseline",
        type=Path,
        help="same driver with the previous eager encoder (omit for a same-build control)",
    )
    verify = modes.add_parser("verify")
    verify.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        print(json.dumps(measure(args)["summary"], indent=2))
    else:
        fixtures = {}
        for path in args.reports:
            report = json.loads(gzip.decompress(path.read_bytes()))
            if report["summary"] != summarize(report):
                raise ValueError(f"summary mismatch in {path}")
            evidence = report["lengths"], report["dump_sha256"]
            if fixtures.setdefault(report["dataset"], evidence) != evidence:
                raise ValueError(f"cross-run output mismatch in {path}")
            print(path.name, len(report["pairs"]), report["summary"]["warm"]["latency"])
            if not report["control"]:
                print("Sustained lead", [sustained_lead(p) for p in report["pairs"]])


if __name__ == "__main__":
    main()
