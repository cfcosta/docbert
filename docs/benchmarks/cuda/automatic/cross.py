"""Inspect F32 CPU and CUDA rank changes on the same SciDocs index.

This is a diagnostic for the strict --compare-cuda failure. The acceptance
gate remains in scripts/bench-mcp.py. Both packages use their own defaults
for candidate selection. Only IDs, ranks, scores and digests are saved.
"""

import argparse
import hashlib
import json
import math
import os
import runpy
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parents[4] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from bench_fixture import digest, read_report
from latency import error_summary
from scifact import read_archive

bench = runpy.run_path(str(SCRIPTS / "bench-mcp.py"))
TOOLS = ("semantic_search", "search")


def responses(exe, folder, model, archive):
    corpus, queries, judgments = read_archive(archive, "scidocs")
    settings = SimpleNamespace(
        dataset="scidocs",
        default_model=True,
        model=model.resolve(),
        dtype="f32",
        count=len(judgments),
        tools=TOOLS,
        fits=False,
        memory=False,
        pairs=0,
        samples=True,
    )
    fixture = bench["fixture"](settings, folder, corpus)
    if fixture["layout"]["cache_bound_bytes"] <= 512 << 20:
        raise ValueError("expected both devices to shortlist")
    env = dict(
        os.environ,
        DOCBERT_EMBEDDING_DTYPE="f32",
        DOCBERT_DATA_DIR=str(folder.resolve() / "data"),
        HF_HUB_OFFLINE="1",
    )
    for key in ("DOCBERT_MODEL", "DOCBERT_EMBEDDING_BATCH_SIZE"):
        env.pop(key, None)
    capture = {}
    bench["replay"](
        settings, env, exe.resolve(), "auto", queries, judgments, capture=capture
    )
    return capture


def pack(cpu, cuda):
    def fingerprint(answers):
        sha = hashlib.sha256()
        for key in sorted(answers):
            sha.update(
                json.dumps(answers[key], sort_keys=True, allow_nan=False).encode()
                + b"\n"
            )
        return sha.hexdigest()

    def hits(result):
        rows = result["structuredContent"]["results"]
        scores = {r["path"][:-3]: r["score"] for r in rows}
        if len(scores) != len(rows) or len(rows) != 10:
            raise ValueError("expected ten distinct documents")
        return scores

    for tool in TOOLS:
        a, b = cpu[tool], cuda[tool]
        if a.keys() != b.keys():
            raise ValueError("different queries")
        rows = {}
        for key in a:
            left, right = hits(a[key]), hits(b[key])
            if left.keys() != right.keys():
                raise ValueError(f"different members on {key}")
            # Store one row per returned document in CPU rank order.
            ranks = {doc: i for i, doc in enumerate(right, 1)}
            rows[key] = [[doc, ranks[doc], left[doc], right[doc]] for doc in left]
        yield tool, {"cpu": fingerprint(a), "cuda": fingerprint(b), "rows": rows}


def summarize(record, cuda):
    errors = Counter()
    swapped = []
    drift = {}
    if record["rows"].keys() != cuda["ranked"].keys():
        raise ValueError("missing judged queries")
    for key, rows in record["rows"].items():
        if sorted(r[1] for r in rows) != list(range(1, 11)):
            raise ValueError("invalid ranks")
        cpu_docs = [r[0] for r in rows]
        gpu_rows = sorted(rows, key=lambda r: r[1])
        gpu_docs = [r[0] for r in gpu_rows]
        if gpu_docs != cuda["ranked"][key]:
            raise ValueError("different CUDA ranking")
        if cpu_docs != gpu_docs:
            swapped.append(key)
        for docs, field in ((rows, 2), (gpu_rows, 3)):
            scores = [r[field] for r in docs]
            if scores != sorted(scores, reverse=True) or not all(
                map(math.isfinite, scores)
            ):
                raise ValueError("invalid scores")
        for doc, _, a, b in rows:
            errors[abs(a - b)] += 1
            if abs(a - b) > 1e-4:
                drift.setdefault(key, []).append(doc)
    return {
        "changed_order": swapped,
        "over_tolerance": drift,
        "changed_scores": errors.total() - errors[0.0],
        "absolute_errors": error_summary(errors),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "cuda", "model", "archive", "fixture"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "results", type=Path, help="folder with the CPU and CUDA reports"
    )
    args = parser.parse_args()
    result = dict(
        pack(
            *(
                responses(exe, args.fixture, args.model, args.archive)
                for exe in (args.cpu, args.cuda)
            )
        )
    )
    result["packages"] = {k: digest(getattr(args, k)) for k in ("cpu", "cuda")}
    reference = read_report(args.results / "mcp/scidocs-f32-a.json.gz")
    cpu = read_report(args.results / "checks/scidocs-cpu-a.json")
    summary = {}
    for tool in TOOLS:
        gpu = reference["responses"][tool]
        if (
            result[tool]["cpu"] != cpu[tool]["digest"]
            or result[tool]["cuda"] != gpu["digest"]
        ):
            raise ValueError("rerun differs from the measured responses")
        summary[tool] = summarize(result[tool], gpu)
    (args.results / "checks/scidocs-f32-summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
