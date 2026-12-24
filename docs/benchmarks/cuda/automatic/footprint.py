"""Measure document GPU memory in separate processes with exact output checks."""

import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, "scripts")
from bench_fixture import digest
from latency import percentiles_ms

memory = runpy.run_path("scripts/bench-mcp.py")["server_memory_mib"]


def probe(exe, model, batch, dump):
    command = [
        exe,
        "--model",
        model,
        "--docs",
        "128",
        "--batch-size",
        str(batch),
        "--repeats",
        "10",
        "--timed-corpus",
        "--dump",
        dump,
    ]
    samples = []
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while process.poll() is None:
            try:
                samples.append(memory(process.pid))
            except ValueError:
                # It takes time to set up and release the CUDA context.
                pass
        result = json.load(process.stdout)
    if (
        process.returncode
        or result["batch_size"] != batch
        or result["dtype"] != "bf16"
        or "cuda" not in result["device"].lower()
        or result["checked_samples"] != 10
        or result["docs"] != 128
        or result["total_valid_tokens"] != 17205
        or len(samples) < 2
    ):
        raise ValueError("memory probe failed")
    sha = digest(dump)
    dump.unlink()
    return sha, result.get("cuda_document_pairs"), samples


def compare(a, b, model, batch):
    report = {"memory_mib": [], "document_pairs": {}}
    with TemporaryDirectory() as tmp:
        for order in ("ab", "ba", "ab", "ba"):
            pair = {}
            for key in order:
                sha, count, values = probe(
                    a if key == "a" else b, model, batch, Path(tmp) / "data"
                )
                if sha != report.setdefault("dump_sha256", sha):
                    raise ValueError("output changed")
                if count != report["document_pairs"].setdefault(key, count) or (
                    key == "b" and (not count or count % 10)
                ):
                    raise ValueError("missing or unstable document overlap")
                pair[key] = values
            report["memory_mib"].append(pair)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    results = {
        "binaries": {"a": digest(args.baseline), "b": digest(args.candidate)},
        "model": args.model.name,
        "batches": {},
    }
    for batch in (64, 32, 16):
        row = compare(args.baseline, args.candidate, args.model, batch)
        results["batches"][batch] = row
        print(batch, row["document_pairs"], file=sys.stderr, flush=True)
        for key in "ab":
            dist = percentiles_ms(max(pair[key]) for pair in row["memory_mib"])
            print(
                key,
                "peak MiB",
                *(dist[p + "_ms"] for p in ("p50", "p99", "p100")),
                file=sys.stderr,
            )
    print(json.dumps(results, indent=2))
