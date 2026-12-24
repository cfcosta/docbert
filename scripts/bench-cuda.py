"""Run AB/BA pairs and reject changed timed outputs, including padding.

Usage: bench-cuda.py MODE BASELINE CANDIDATE PAIRS [benchmark arguments ...]
MODE is plaid, documents, queries, index or retrieval. Redirect standard output to save the run.
Both binaries must implement the same version of the benchmark interface.
For document, query and retrieval runs with individual measurements,
samples_ms retains the calls in order. latency pools them by arm for
p50, nearest-rank p99 and p100. summary compares process statistics.
Index runs keep separate wall, PLAID and total distributions for each arm.
For retrieval FIXTURE all resident, A decodes the full index on each search
and B prepares it once per process. Use FIXTURE resident to test both warm.
Use FIXTURE resident-80 or resident-800 to measure exhaustive top-k selection.
Pass --cpu-replay before retrieval to compare two CPU builds on a CUDA fixture.
"""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from latency import percentiles_ms


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(exe, mode, flags, dump, cpu_replay=False):
    if mode == "plaid":
        command = [exe, dump, *flags]
    elif mode == "retrieval":
        command = [exe, "replay-cpu" if cpu_replay else "replay", dump, *flags]
    elif mode == "index":
        command = [exe, "--plaid", "--dump", dump, *flags]
    else:
        command = [exe, "--timed-corpus", "--dump", dump, *flags]
        if mode == "queries":
            command.append("--queries")
    result = json.loads(subprocess.check_output(command))
    if mode == "plaid":
        # Each process records 21 synchronized samples per operation.
        times = {
            k: statistics.median(result[k])
            for k in ("assignment_ms", "encoding_ms", "search_ms")
        }
    else:
        if cpu_replay:
            if result["device"] != "cpu":
                raise ValueError("expected CPU retrieval")
        elif "cuda" not in result["device"].lower():
            raise ValueError("expected CUDA")
        if mode == "index":
            times = {
                k: statistics.median(result[k])
                for k in ("wall_ms", "plaid_ms", "total_ms")
            }
        elif mode in ("queries", "retrieval"):
            times = {k: result[k] for k in ("query_ms_p50", "query_ms_p95")}
            if mode == "retrieval":
                times["search_ms"] = result["search_ms"]
        else:
            times = {"wall_ms": statistics.median(result["wall_ms"])}
    if any(not math.isfinite(t) or t <= 0 for t in times.values()):
        raise ValueError(f"invalid timings {times}")
    if dump.stat().st_size == 0:
        raise ValueError("empty output")
    digest = sha256(dump)
    dump.unlink()
    runtime = {
        key: result[key]
        for key in (
            "device",
            "dtype",
            "batch_size",
            "uniform",
            "checked_samples",
            "submission_batch",
            "docs",
            "total_valid_tokens",
            "cuda_document_pairs",
            "repeats",
            "rows",
            "centroids",
            "bits",
            "hits",
        )
        if key in result
    }
    setup = None
    if mode == "retrieval" and "resident_bytes" in result:
        setup = {k: result[k] for k in ("resident_bytes", "prepare_ms", "first_ms")}
        if (setup["resident_bytes"] > 0) != flags[1].startswith("resident"):
            raise ValueError("unexpected snapshot dispatch")
        if any(not math.isfinite(t) or t < 0 for t in setup.values()):
            raise ValueError("invalid retrieval preparation data")
    elif mode == "retrieval" and flags[1].startswith("resident"):
        raise ValueError("no CUDA snapshot measurement")
    samples = None
    if mode == "index":
        samples = {k: result[k] for k in times}
        for series in samples.values():
            if len(series) != result["repeats"]:
                raise ValueError("timings and checked samples disagree")
            percentiles_ms(series)
        for wall, plaid, total in zip(
            samples["wall_ms"], samples["plaid_ms"], samples["total_ms"], strict=True
        ):
            if not math.isclose(wall + plaid, total, rel_tol=1e-12):
                raise ValueError("index timings do not add up")
        return times, digest, runtime, setup, samples
    if mode == "documents":
        samples = result["wall_ms"]
    elif mode in ("queries", "retrieval"):
        samples = result.get("query_ms")  # Older binaries only report summaries.
    if samples is not None:
        distribution = percentiles_ms(samples)
        if len(samples) != result["checked_samples"] or (
            mode == "documents" and len(samples) != result["repeats"]
        ):
            raise ValueError("timings and checked samples disagree")
        prefix = "wall_ms" if mode == "documents" else "query_ms"
        for p in ("p50", "p99", "p100"):
            field = f"{prefix}_{p}"
            if field in result and not math.isclose(
                result[field], distribution[f"{p}_ms"], rel_tol=1e-12
            ):
                raise ValueError(f"{field} disagrees with individual timings")
    return times, digest, runtime, setup, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-replay", action="store_true", help="require CPU for the retrieval replay"
    )
    parser.add_argument(
        "mode", choices=["plaid", "documents", "queries", "index", "retrieval"]
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("pairs", type=int)
    parser.add_argument("flags", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.cpu_replay and (
        args.mode != "retrieval"
        or any(k.startswith("resident") for k in args.flags[1:])
    ):
        parser.error("--cpu-replay requires retrieval without a CUDA cache")
    if args.pairs < 2 or args.pairs % 2:
        parser.error("use a positive even number of pairs")
    if set(args.flags) & {
        "--cpu",
        "--queries",
        "--dump",
        "--compare",
        "--timed-corpus",
        "--plaid",
    }:
        parser.error("the runner selects the backend, corpus and dump paths")
    binaries = {"a": args.baseline.resolve(), "b": args.candidate.resolve()}
    flags = args.flags.copy()
    if "--model" in flags:
        i = flags.index("--model") + 1
        model = Path(flags[i]).resolve()
        if not model.is_dir():
            parser.error("--model requires a local snapshot")
        flags[i] = model.name
    output = {
        "mode": args.mode,
        "args": flags,
        "binaries": {key: sha256(exe) for key, exe in binaries.items()},
        "pairs": [],
    }
    commands = dict.fromkeys(binaries, args.flags)
    if args.mode == "retrieval":
        if flags[1:] == ["all", "resident"]:
            commands = {
                key: [args.flags[0], mode]
                for key, mode in zip(binaries, flags[1:], strict=True)
            }
        elif len(flags) != 2 or flags[1] not in (
            "10",
            "80",
            "100",
            "800",
            "all",
            "resident",
            "resident-80",
            "resident-800",
        ):
            parser.error(
                "retrieval requires FIXTURE 10|80|100|800|all|resident|resident-80|resident-800 or FIXTURE all resident"
            )
        folder = Path(flags[0])
        flags[0] = folder.name
        output["fixture"] = {
            f: sha256(folder / f) for f in ("plaid.idx", "queries.json")
        }
    with TemporaryDirectory() as tmp:
        dump = Path(tmp) / "output.bin"
        for i in range(args.pairs):
            order = "ab" if i % 2 == 0 else "ba"
            pair = {}
            raw = {}
            for key in order:
                times, digest, runtime, setup, samples = run(
                    binaries[key], args.mode, commands[key], dump, args.cpu_replay
                )
                if samples is not None:
                    raw[key] = samples
                if setup is not None:
                    output.setdefault("preparation", {}).setdefault(key, []).append(
                        setup
                    )
                if args.mode == "documents":
                    count = runtime.pop("cuda_document_pairs", None)
                    if count is not None and (
                        type(count) is not int
                        or count < 0
                        or count % runtime["repeats"]
                    ):
                        raise ValueError("invalid CUDA document pair count")
                    if (
                        output.setdefault("document_pairs", {}).setdefault(key, count)
                        != count
                    ):
                        raise ValueError("CUDA document pair count changed")
                else:
                    runtime.pop("cuda_document_pairs", None)
                if output.setdefault("runtime", runtime) != runtime:
                    raise ValueError(f"runtime changed in pair {i + 1}, binary {key}")
                if output.setdefault("dump_sha256", digest) != digest:
                    raise ValueError(
                        f"output changed in pair {i + 1}, binary {key} "
                        f"({output['dump_sha256']} -> {digest})"
                    )
                pair[key] = times
            print(i + 1, order, pair, file=sys.stderr, flush=True)
            output["pairs"].append(pair)
            if raw:
                output.setdefault("samples_ms", []).append(raw)
    if "samples_ms" in output:
        samples = output["samples_ms"]
        if len(samples) != args.pairs or any(len(p) != 2 for p in samples):
            raise ValueError("incomplete latency samples across binaries")
        if args.mode == "index":
            output["latency"] = {
                metric: {
                    side: percentiles_ms(
                        t for pair in samples for t in pair[side][metric]
                    )
                    for side in "ab"
                }
                for metric in samples[0]["a"]
            }
        else:
            output["latency"] = {
                side: percentiles_ms(t for pair in samples for t in pair[side])
                for side in "ab"
            }
    summary = {}
    for metric in output["pairs"][0]["a"]:
        a = [p["a"][metric] for p in output["pairs"]]
        b = [p["b"][metric] for p in output["pairs"]]
        ratios = [x / y for x, y in zip(a, b, strict=True)]
        summary[metric] = {
            "a": statistics.median(a),
            "b": statistics.median(b),
            "median_speedup": statistics.median(ratios),
            "wins": sum(x > 1 for x in ratios),
        }
    output["summary"] = summary
    print(json.dumps(output, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
