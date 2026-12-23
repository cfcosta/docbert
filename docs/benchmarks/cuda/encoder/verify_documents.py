"""Recompute the paired document timings and check the recorded output digests."""

import gzip
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts"))
from latency import percentiles_ms

MODEL = "25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639"
DUMPS = {
    16: "4a7e7cc903d299d9771216f7c1f394fe1bb05dd26f6c80de63783e7a53cecf7e",
    64: "7bcd1c9cc3a3abf708652cc60183cfcec303389904d691407038bea21bdf4609",
}
VARIANTS = ("base", "edges", "regs", "rot", "combined", "warps")


def check(name, run, repeats, binaries):
    prefix, variant = name.split("-")
    size = int(prefix[1:])
    runtime = {
        "device": "Cuda { gpu_id: 0 }",
        "dtype": "bf16",
        "batch_size": size,
        "parallel_batches": False,
        "uniform": False,
        "checked_samples": repeats,
        "docs": 128,
        "total_valid_tokens": 17205,
        "repeats": repeats,
    }
    args = [
        "--model",
        MODEL,
        "--docs",
        "128",
        "--batch-size",
        str(size),
        "--repeats",
        str(repeats),
    ]
    if run["mode"] != "documents" or run["args"] != args or run["runtime"] != runtime:
        raise ValueError(f"{name} changed workload")
    if run["dump_sha256"] != DUMPS[size]:
        raise ValueError(f"{name} changed embeddings")
    for arm, key in [("a", "base"), ("b", variant)]:
        digest = run["binaries"][arm]
        if (
            len(bytes.fromhex(digest)) != 32
            or binaries.setdefault(key, digest) != digest
        ):
            raise ValueError(f"{name} changed binary")
    pairs = run["pairs"]
    if len(pairs) != 12:
        raise ValueError(f"{name} wrong number of pairs")
    raw = run.get("samples_ms")
    if repeats == 20 and (not raw or len(raw) != len(pairs)):
        raise ValueError(f"{name} missing individual samples")
    for i, pair in enumerate(pairs):
        if list(pair) != list(("ab", "ba")[i % 2]):
            raise ValueError(f"{name} changed pair order")
        if raw is None:
            continue
        if list(raw[i]) != list(pair):
            raise ValueError(f"{name} inconsistent sample order")
        for side, values in raw[i].items():
            if (
                len(values) != repeats
                or statistics.median(values) != pair[side]["wall_ms"]
            ):
                raise ValueError(f"{name} inconsistent process timings")
    ratios = [p["a"]["wall_ms"] / p["b"]["wall_ms"] for p in pairs]
    expected = {
        side: statistics.median(p[side]["wall_ms"] for p in pairs) for side in "ab"
    }
    expected.update(
        median_speedup=statistics.median(ratios), wins=sum(r > 1 for r in ratios)
    )
    if run["summary"]["wall_ms"] != expected:
        raise ValueError(f"{name} inconsistent paired summary")
    if raw is None:
        return
    pooled = {side: percentiles_ms(t for p in raw for t in p[side]) for side in "ab"}
    if run["latency"] != pooled:
        raise ValueError(f"{name} inconsistent percentiles")
    cells = [
        " → ".join(f"{pooled[s][k]:.2f}" for s in "ab")
        for k in ("p50_ms", "p99_ms", "p100_ms")
    ]
    print(
        f"| {size} | {variant} |",
        " | ".join(cells),
        f"| {expected['median_speedup']:.3f}× | {expected['wins']}/12 |",
    )


def verify(data):
    full = {f"d{n}-{v}" for n in DUMPS for v in VARIANTS}
    pilot = (full - {"d16-rot"}) | {"d64-head", "d64-packed"}
    binaries = {}
    for group, names, repeats in [("pilot", pilot, 5), ("full", full, 20)]:
        if data[group].keys() != names:
            raise ValueError(f"missing or unexpected {group} cases")
        for key, run in data[group].items():
            check(key, run, repeats, binaries)
    if len(set(binaries.values())) != len(binaries):
        raise ValueError("expected a distinct executable for every variant")


if __name__ == "__main__":
    with gzip.open(HERE / "trials/documents.json.gz") as f:
        verify(json.load(f))
